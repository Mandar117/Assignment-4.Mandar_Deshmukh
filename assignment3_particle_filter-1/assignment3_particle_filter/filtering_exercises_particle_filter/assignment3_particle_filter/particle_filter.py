from typing import Tuple

import numpy as np

from filtering_exercises_particle_filter.environments.multimodal_world import MultiModalWorld


class ParticleFilter:
    """
    Particle Filter implementation for robot localization.
    Handles non-Gaussian distributions and multimodal beliefs.

    State: [x, y, heading]
    Control: [forward_velocity, angular_velocity]
    """

    def __init__(self, env: MultiModalWorld, num_particles: int = 100):
        """Initialize particle filter with environment and number of particles."""
        self.env = env
        self.n_particles = num_particles
        
        
        self._initialize_particles(num_particles)
        # Initialize uniform weights
        self.weights = np.ones(num_particles) / num_particles
        
        # Motion model noise parameters
        self.alpha1 = 0.1  # Noise in forward motion
        self.alpha2 = 0.1  # Noise in rotation
        
        # Measurement model parameters
        self.sigma_range = env.sensor_noise_std
        self.sigma_bearing = env.sensor_noise_std
        
        # Resampling parameters
        self.resampling_noise = 0.02  # Small noise to add after resampling
        
        # Store history for debugging
        self.particle_history = [self.particles.copy()]
        self.weight_history = [self.weights.copy()]

    def _initialize_particles(self, num_particles: int = None):
        # Initialize particles uniformly in free space
        self.particles = np.zeros((num_particles, 3))  # x, y, heading
        for i in range(num_particles):
            while True:
                x = np.random.uniform(0, self.env.size[0])
                y = np.random.uniform(0, self.env.size[1])
                if not self.env._check_collision(np.array([x, y])):
                    break
            self.particles[i] = [x, y, np.random.uniform(-np.pi, np.pi)]

    def predict(self, action: np.ndarray):
        """
        Implement the Particle Filter prediction step.
        
        This method implements the prediction step by propagating each particle
        through the motion model with noise. The motion model accounts for the
        robot's unicycle dynamics.
        
        Implementation steps:
        1. Extract control inputs:
           - forward_vel = action[0]
           - angular_vel = action[1]
        
        2. For each particle:
           - Add Gaussian noise to control inputs using alpha1 and alpha2
           - Update particle state using noisy unicycle model:
             * dx = noisy_vel * cos(theta) * dt
             * dy = noisy_vel * sin(theta) * dt
             * dtheta = noisy_angular_vel * dt
           - check if the particle is in collision, if it is, resample it
           - Normalize heading to [-π, π]
        
        3. Store updated particles in history
        
        Parameters:
            action (np.ndarray): [forward_velocity, angular_velocity]
        """
        # Extract control inputs
        forward_vel = action[0]
        angular_vel = action[1]
        dt = 0.1  # Time step
        
        # Propagate each particle
        for i in range(self.n_particles):
            # Get current particle state
            x, y, theta = self.particles[i]
            
            # Add Gaussian noise to control inputs
            # Note: The noise variance is proportional to the square of the velocity
            # np.random.normal takes standard deviation, not variance
            # So we use: std_dev = alpha * velocity
            noise_v = np.random.normal(0, self.alpha1 * abs(forward_vel))
            noise_omega = np.random.normal(0, self.alpha2 * abs(angular_vel))
            
            # Noisy control inputs
            noisy_vel = forward_vel + noise_v
            noisy_angular_vel = angular_vel + noise_omega
            
            # Update particle state using unicycle model
            new_x = x + noisy_vel * np.cos(theta) * dt
            new_y = y + noisy_vel * np.sin(theta) * dt
            new_theta = theta + noisy_angular_vel * dt
            
            # Normalize heading to [-π, π]
            new_theta = np.arctan2(np.sin(new_theta), np.cos(new_theta))
            
            # Check for collision
            new_pos = np.array([new_x, new_y])
            if self.env._check_collision(new_pos):
                # Particle hit a wall - reinitialize it randomly in free space
                while True:
                    x_rand = np.random.uniform(0, self.env.size[0])
                    y_rand = np.random.uniform(0, self.env.size[1])
                    if not self.env._check_collision(np.array([x_rand, y_rand])):
                        break
                self.particles[i] = [x_rand, y_rand, np.random.uniform(-np.pi, np.pi)]
            else:
                # Update particle with new state
                self.particles[i] = [new_x, new_y, new_theta]
        
        # Store updated particles in history
        self.particle_history.append(self.particles.copy())

    def update(self, measurements: np.ndarray):
        """
        Implement the Particle Filter update step.
        
        This method implements the update step by computing importance weights
        for each particle based on how well the actual measurements match the expected
        measurements from that particle's state.
        
        Implementation steps:
        1. For each particle:
           - Get expected measurements using self._get_expected_measurements()
           - Compute measurement likelihood:
             * For each beam:
               - Calculate range error
               - Compute Gaussian probability
               - Multiply probabilities for final likelihood
           - Update particle weight: weight *= likelihood
        
        2. Normalize weights:
           - Sum of weights should be 1.0
           - Handle numerical underflow
        
        3. Store updated weights in history
        
        Parameters:
            measurements (np.ndarray): Array of beam distances
        """
        # Update weights for each particle
        for i in range(self.n_particles):
            # Get expected measurements for this particle
            expected_measurements = self._get_expected_measurements(self.particles[i])
            
            # Compute likelihood for this particle
            # Using Gaussian measurement model: exp(-0.5 * ((z - z_expected) / sigma)^2)
            likelihood = 1.0
            
            for j in range(len(measurements)):
                # Calculate range error
                error = measurements[j] - expected_measurements[j]
                
                # Compute Gaussian probability for this beam
                # Using the formula: exp(-0.5 * (error / sigma)^2)
                prob = np.exp(-0.5 * (error / self.sigma_range) ** 2)
                
                # Multiply probabilities (product of likelihoods for all beams)
                likelihood *= prob
            
            # Update particle weight
            self.weights[i] *= likelihood
        
        # Normalize weights
        weight_sum = np.sum(self.weights)
        
        # Handle numerical underflow (all weights very small)
        if weight_sum < 1e-50:
            # Reset to uniform distribution if all weights collapsed
            self.weights = np.ones(self.n_particles) / self.n_particles
        else:
            # Normalize so weights sum to 1
            self.weights = self.weights / weight_sum
        
        # Store updated weights in history
        self.weight_history.append(self.weights.copy())

    def resample(self):
        """
        Implement the Particle Filter resampling step.
        
        This method implements the resampling step. 
        After resampling, add small noise to particles to
        prevent particle depletion.
        
        Implementation steps:
        1. Implement resampling:
            - resample all particles according to their weights
            - Try using np.random.choice() to resample particles
        
        2. Create new particle array:
           - Copy selected particles
           - Add small random noise (self.resampling_noise)
           - Normalize headings to [-π, π]
        
        3. Reset weights to uniform:
           - All weights should be 1/N
        
        4. Store new particles and weights in history
        """
        # Resample particles according to their weights
        # np.random.choice can select indices based on probability distribution
        indices = np.random.choice(
            self.n_particles, 
            size=self.n_particles, 
            replace=True, 
            p=self.weights
        )
        
        # Create new particle array from selected particles
        new_particles = self.particles[indices].copy()
        
        # Add small random noise to prevent particle depletion
        # This helps maintain diversity in the particle set
        for i in range(self.n_particles):
            # Add noise to x and y
            new_particles[i, 0] += np.random.normal(0, self.resampling_noise)
            new_particles[i, 1] += np.random.normal(0, self.resampling_noise)
            # Add noise to heading
            new_particles[i, 2] += np.random.normal(0, self.resampling_noise)
            
            # Normalize heading to [-π, π]
            new_particles[i, 2] = np.arctan2(
                np.sin(new_particles[i, 2]), 
                np.cos(new_particles[i, 2])
            )
        
        # Update particles
        self.particles = new_particles
        
        # Reset weights to uniform
        self.weights = np.ones(self.n_particles) / self.n_particles
        
        # Store new particles and weights in history
        self.particle_history.append(self.particles.copy())
        self.weight_history.append(self.weights.copy())


    def _get_expected_measurements(self, state: np.ndarray) -> np.ndarray:
        """Get expected measurements for a particle state."""
        # Create a fake particle state for the environment
        self.env.agent_pos = state[:2]
        self.env.agent_heading = state[2]
        
        # Get sensor readings from environment
        return self.env._get_sensor_reading()

    def estimate_state(self) -> np.ndarray:
        """
        Implement state estimation from particles.
        
        This method computes the weighted mean state from the particle set.
        Special care must be taken to handle the circular nature of the heading angle.
        
        Implementation steps:
        1. Compute weighted mean for x and y:
           - Simple weighted average using particle positions and weights
        
        2. Compute weighted mean for heading:
           - Convert angles to unit vectors
           - Take weighted average of vectors
           - Convert back to angle
        
        Returns:
            np.ndarray: Estimated state [x, y, heading]
        """
        # Compute weighted mean for x and y positions
        x_estimate = np.sum(self.weights * self.particles[:, 0])
        y_estimate = np.sum(self.weights * self.particles[:, 1])
        
        # Compute weighted mean for heading using circular statistics
        # Convert angles to unit vectors, take weighted average, convert back
        
        # Compute weighted sum of sin and cos components
        sin_sum = np.sum(self.weights * np.sin(self.particles[:, 2]))
        cos_sum = np.sum(self.weights * np.cos(self.particles[:, 2]))
        
        # Convert back to angle using atan2
        heading_estimate = np.arctan2(sin_sum, cos_sum)
        
        # Return estimated state
        return np.array([x_estimate, y_estimate, heading_estimate])

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return current state estimate and particles."""
        return self.estimate_state(), self.particles.copy()

    def get_particles(self) -> np.ndarray:
        """Return current particles."""
        return self.particles.copy()

    def get_weights(self) -> np.ndarray:
        """Return current weights."""
        return self.weights.copy()

    def get_history(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the history of particles and weights."""
        return np.array(self.particle_history), np.array(self.weight_history)

    def reset(self, num_particles: int = None):
        """Reset the filter state."""
        if num_particles is not None:
            self.n_particles = num_particles
        
        # Reinitialize particles
        self.particles = np.zeros((self.n_particles, 3))
        for i in range(self.n_particles):
            while True:
                x = np.random.uniform(0, self.env.size[0])
                y = np.random.uniform(0, self.env.size[1])
                if not self.env._check_collision(np.array([x, y])):
                    break
            self.particles[i] = [x, y, np.random.uniform(-np.pi, np.pi)]
        
        # Reset weights
        self.weights = np.ones(self.n_particles) / self.n_particles
        
        # Clear history
        self.particle_history = [self.particles.copy()]
        self.weight_history = [self.weights.copy()]