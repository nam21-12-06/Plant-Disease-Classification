"""Automated tests for config, data pipeline, models, and Grad-CAM."""

from __future__ import annotations

from PIL import Image
import pytest
import torch

from src.config import (
    CLASS_NAMES,
    IMG_SIZE,
    MODEL_SPECS,
    NUM_CLASSES,
    TEST_IMAGES_DIR,
    infer_test_image_label,
)
from src.data import (
    IMAGE_EXTENSIONS,
    FastUint8LeafDataset,
    build_transform,
    extract_source_group_id,
    gpu_augment_batch,
    load_test_samples,
    make_norm_tensors,
    prepare_batch_on_device,
)
from src.gradcam import generate_gradcam, overlay_heatmap, prepare_image
from src.models import (
    build_model,
    load_model_from_checkpoint,
    load_resume_checkpoint,
    resume_checkpoint_path,
    save_resume_checkpoint,
)
from src.train import EarlyStopping, PhaseConfig, _train_phase


def test_class_names_count() -> None:
    assert len(CLASS_NAMES) == NUM_CLASSES == 38
    assert len(set(CLASS_NAMES)) == 38


def test_extract_source_group_id() -> None:
    cls = "Apple___Apple_scab"
    a = extract_source_group_id("00075aa8___FREC_Scab 3335.JPG", cls)
    b = extract_source_group_id("00075aa8___FREC_Scab 3335_270deg.JPG", cls)
    c = extract_source_group_id("00075aa8___FREC_Scab 3335_new30degFlipLR.JPG", cls)
    assert a == b == c


def test_test_images_mapping() -> None:
    samples = load_test_samples(TEST_IMAGES_DIR)
    assert len(samples) == 33
    for path, label_idx in samples:
        assert path.suffix.lower() in IMAGE_EXTENSIONS
        assert 0 <= label_idx < NUM_CLASSES
        assert infer_test_image_label(path.name) == CLASS_NAMES[label_idx]


def test_fast_uint8_dataset_and_batch_prep() -> None:
    samples = load_test_samples(TEST_IMAGES_DIR)[:4]
    ds = FastUint8LeafDataset(samples)
    img, label = ds[0]
    assert img.dtype == torch.uint8
    assert tuple(img.shape) == (3, IMG_SIZE[0], IMG_SIZE[1])
    assert 0 <= label < NUM_CLASSES

    batch = torch.stack([ds[i][0] for i in range(4)])
    spec = MODEL_SPECS["mobilenet"]
    mean_t, std_t = make_norm_tensors(spec, torch.device("cpu"))
    out_train = prepare_batch_on_device(batch, mean_t, std_t, torch.device("cpu"), is_train=True)
    out_eval = prepare_batch_on_device(batch, mean_t, std_t, torch.device("cpu"), is_train=False)
    assert tuple(out_train.shape) == (4, 3, IMG_SIZE[0], IMG_SIZE[1])
    assert tuple(out_eval.shape) == (4, 3, IMG_SIZE[0], IMG_SIZE[1])
    assert out_train.dtype == torch.float32
    assert gpu_augment_batch(batch.float().div(255.0)).shape == batch.shape


@pytest.mark.parametrize("model_key", list(MODEL_SPECS.keys()))
def test_model_forward_and_gradcam_untrained(model_key: str) -> None:
    spec = MODEL_SPECS[model_key]
    model = build_model(model_key, pretrained=False)
    model.eval()

    dummy_img = Image.new("RGB", (300, 220), color=(90, 140, 70))
    tensor, original_rgb = prepare_image(dummy_img, spec)
    assert tuple(tensor.shape) == (1, 3, IMG_SIZE[0], IMG_SIZE[1])
    assert original_rgb.shape == (IMG_SIZE[0], IMG_SIZE[1], 3)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        pred_conf = float(probs[pred_idx].item())

    heatmap, cam_idx, cam_conf = generate_gradcam(model, tensor)
    assert heatmap.ndim == 2
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0001
    assert cam_idx == pred_idx
    assert abs(cam_conf - pred_conf) < 1e-5

    blended = overlay_heatmap(original_rgb, heatmap)
    assert blended.shape == original_rgb.shape


@pytest.mark.parametrize("model_key", list(MODEL_SPECS.keys()))
def test_saved_checkpoint_gradcam_consistency(model_key: str) -> None:
    spec = MODEL_SPECS[model_key]
    if not spec.checkpoint_path.exists():
        pytest.skip(f"Checkpoint not present yet: {spec.checkpoint_path}")

    model = load_model_from_checkpoint(model_key, device="cpu")
    sample_path, _ = load_test_samples(TEST_IMAGES_DIR)[0]
    with Image.open(sample_path) as img:
        tensor, _ = prepare_image(img, spec)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        pred_conf = float(probs[pred_idx].item())

    _, cam_idx, cam_conf = generate_gradcam(model, tensor)
    assert cam_idx == pred_idx
    assert abs(cam_conf - pred_conf) < 1e-5


def test_early_stopping_logic_and_serialization() -> None:
    es = EarlyStopping(patience=2, min_delta=1e-2)
    assert es.step(1.00) is False
    assert es.counter == 0
    # Tiny improvement (< min_delta) counts as stale.
    assert es.step(0.995) is False
    assert es.counter == 1
    # Meaningful improvement (> min_delta) resets counter.
    assert es.step(0.95) is False
    assert es.counter == 0
    # Two consecutive non-improving epochs trigger EarlyStopping.
    assert es.step(0.96) is False
    assert es.counter == 1
    assert es.step(0.97) is True
    assert es.stopped is True

    # Verify serialization / restore round-trip.
    restored = EarlyStopping(patience=2, min_delta=1e-2)
    restored.load_state_dict(es.state_dict())
    assert restored.best_score == pytest.approx(0.95)
    assert restored.counter == 2
    assert restored.stopped is True

    # Disabled EarlyStopping never triggers.
    disabled = EarlyStopping(patience=1, enabled=False)
    assert disabled.step(1.0) is False
    assert disabled.step(2.0) is False
    assert disabled.step(3.0) is False


def test_resume_checkpoint_and_early_stopping_in_phase(tmp_path) -> None:
    ckpt_path = tmp_path / "dummy.pt"
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    es = EarlyStopping(patience=3, min_delta=1e-3)
    es.step(0.5)
    es.step(0.6)
    save_resume_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        history={"loss": [0.5, 0.6], "accuracy": [0.7, 0.65], "val_loss": [0.5, 0.6], "val_accuracy": [0.7, 0.65]},
        best_val_loss=0.5,
        phase_idx=0,
        epoch_in_phase=2,
        checkpoint_path=ckpt_path,
        early_stop_state=es.state_dict(),
        phase_completed=False,
        phase_lengths=[],
    )
    assert resume_checkpoint_path(ckpt_path).exists()

    model2 = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 2))
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2, mode="min")
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    meta = load_resume_checkpoint(
        ckpt_path,
        model=model2,
        optimizer=opt2,
        scheduler=sched2,
        scaler=scaler2,
    )
    assert meta["epoch_in_phase"] == 2
    assert meta["phase_completed"] is False
    assert meta["early_stop_state"]["counter"] == 1

    # Verify _train_phase triggers EarlyStopping AND persists counter across resume.
    x = torch.full((4, 3, IMG_SIZE[0], IMG_SIZE[1]), 128, dtype=torch.uint8)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
    dummy_model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(3 * IMG_SIZE[0] * IMG_SIZE[1], 2),
    )
    phase_ckpt = tmp_path / "phase_test.pt"

    # First run: stop after 2 epochs out of 10 with patience=3 -> counter becomes 1.
    phase_part1 = PhaseConfig(name="Test", epochs=2, lr=0.0, patience=3)
    history: dict[str, list[float]] = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_val, _, done1 = _train_phase(
        model=dummy_model,
        train_loader=loader,
        val_loader=loader,
        spec=MODEL_SPECS["baseline"],
        phase=phase_part1,
        checkpoint_path=phase_ckpt,
        device=torch.device("cpu"),
        history=history,
        best_val_loss=float("inf"),
        phase_idx=0,
        start_epoch=1,
        min_delta=1e-4,
        early_stopping_enabled=True,
    )
    assert done1 == 2
    assert len(history["loss"]) == 2

    # Second run: resume at epoch 3 with total epochs=10, patience=3 -> counter goes 2 (epoch 3) -> 3 (epoch 4) -> EarlyStopping!
    phase_part2 = PhaseConfig(name="Test", epochs=10, lr=0.0, patience=3)
    resumed_model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(3 * IMG_SIZE[0] * IMG_SIZE[1], 2),
    )
    _, _, done2 = _train_phase(
        model=resumed_model,
        train_loader=loader,
        val_loader=loader,
        spec=MODEL_SPECS["baseline"],
        phase=phase_part2,
        checkpoint_path=phase_ckpt,
        device=torch.device("cpu"),
        history=history,
        best_val_loss=best_val,
        phase_idx=0,
        start_epoch=3,
        min_delta=1e-4,
        early_stopping_enabled=True,
    )
    assert done2 == 4
    assert len(history["loss"]) == 4

    final_snap = torch.load(resume_checkpoint_path(phase_ckpt), map_location="cpu", weights_only=True)
    assert final_snap["phase_completed"] is True
    assert final_snap["phase_lengths"] == [4]
    assert final_snap["early_stop_state"]["stopped"] is True
    assert final_snap["early_stop_state"]["counter"] == 3
