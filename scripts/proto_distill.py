"""Quick prototype script to verify digits victim/student distillation."""
import numpy as np

from extractlab.data import load_digits_dataset, make_split
from extractlab.models import StudentCNN, TorchClassifier, train_classifier, train_victim


def main() -> None:
    x, y = load_digits_dataset()
    split = make_split(x, y, seed=0)
    victim = train_victim(split.victim_x, split.victim_y, split.num_classes, epochs=25, seed=0)
    victim_acc = (victim.predict(split.test_x) == split.test_y).mean()
    print(f"victim accuracy: {victim_acc:.3f}")

    idx = np.random.default_rng(0).choice(len(split.pool_x), 200, replace=False)
    probs = victim.predict_proba(split.pool_x[idx])
    student_net = train_classifier(StudentCNN(split.num_classes), split.pool_x[idx], probs, epochs=40, seed=0)
    student = TorchClassifier(student_net)
    agree = (student.predict(split.test_x) == victim.predict(split.test_x)).mean()
    print(f"label agreement @ 200 random queries: {agree:.3f}")


if __name__ == "__main__":
    main()
