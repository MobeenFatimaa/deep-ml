import numpy as np


def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def distillation_loss(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float = 1.0,
) -> float:
    """
    Compute knowledge distillation loss.

    L = T^2 * KL(softmax(teacher/T) || softmax(student/T))

    Args:
        student_logits: Logits from student model
        teacher_logits: Logits from teacher model
        temperature: Softmax temperature

    Returns:
        Distillation loss value
    """
    student_arr = np.asarray(student_logits, dtype=float)
    teacher_arr = np.asarray(teacher_logits, dtype=float)

    scaled_student = student_arr / temperature
    scaled_teacher = teacher_arr / temperature

    log_p_student = _log_softmax(scaled_student, axis=-1)
    log_p_teacher = _log_softmax(scaled_teacher, axis=-1)
    p_teacher = np.exp(log_p_teacher)

    kl = np.sum(p_teacher * (log_p_teacher - log_p_student), axis=-1)
    loss = (temperature ** 2) * np.mean(kl)
    return float(loss)