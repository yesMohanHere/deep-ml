import numpy as np

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    grad=np.asarray(gradient, dtype=float)
    mag = float(np.linalg.norm(grad))
    if mag == 0.0:
        zero_vec = np.zeros_like(grad).tolist()
        return {
        "magnitude": 0.0,
        "direction": zero_vec,
        "descent_direction": zero_vec,
    }
    direction = grad/mag
    dd = -direction
    return {
        "magnitude": mag,
        "direction": direction.tolist(),
        "descent_direction": dd.tolist(),
    }