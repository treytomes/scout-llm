"""Report training metrics and corpus progress from local Scout files."""

from pathlib import Path


def check_training_status():
    """Get latest training metrics."""
    project_root = Path(__file__).parent.parent.parent
    log_dir = project_root / "data/training_log"
    logs = sorted(log_dir.glob("training_*.csv"))
    if not logs:
        return None
    log_file = logs[-1]

    # Read last line
    lines = log_file.read_text().strip().split('\n')
    if len(lines) < 2:
        return None

    header = lines[0].split(',')
    latest = lines[-1].split(',')

    return dict(zip(header, latest))


def check_dialogue_generation():
    """Check dialogue generation progress."""
    project_root = Path(__file__).parent.parent.parent
    corpus_dir = project_root / "data/corpus/tinystories_dialogue"

    if not corpus_dir.exists():
        return None

    generated = len(list(corpus_dir.glob("dialogue_*.txt")))

    if generated == 0:
        return None

    return {
        "generated": generated,
        "target": 1000,
        "percent": (generated / 1000) * 100
    }


def main():
    print("\n" + "="*70)
    print("Scout Status Check")
    print("="*70)

    # Training status
    training = check_training_status()
    if training:
        print(f"\n📊 Training Progress:")
        print(f"   Step:     {training.get('step', 'N/A')}")
        print(f"   Loss:     {float(training.get('loss', 0)):.4f}")
        print(f"   Avg Loss: {float(training.get('avg_loss', 0)):.4f}")
        if training.get('val_loss') and training['val_loss']:
            print(f"   Val Loss: {float(training['val_loss']):.4f}")
    else:
        print("\n📊 Training: No active log found")

    # Dialogue generation
    dialogue = check_dialogue_generation()
    if dialogue:
        print(f"\n💬 Dialogue Generation:")
        print(f"   Progress: {dialogue['generated']}/{dialogue['target']} ({dialogue['percent']:.1f}%)")

    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()