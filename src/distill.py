"""
Knowledge distillation is handled by src.train: a config with
``distillation.teacher_checkpoint`` trains the student with

    loss = task_loss + alpha * (MSE(student_dialect, teacher_dialect)
                               + MSE(student_standard, teacher_standard))

    python -m src.distill --config configs/experiments/student_kd.yaml \
        --set distillation.teacher_checkpoint=runs/mamba3_triplet/seed42/best.pt
"""

from src.train import main

if __name__ == "__main__":
    main()
