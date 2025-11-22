from typing import List, Tuple

import numpy as np

from filtering_exercises_bayes.environments import GridWorld


class BayesFilter:
    """
    Bayes Filter implementation for GridWorld localization.
    Maintains and updates a belief state over all possible grid positions.
    """

    def __init__(self, env: GridWorld):
        self.env = env
        self.grid_size = env.size

        # Initialize uniform belief over all free spaces
        self.belief = np.zeros(self.grid_size)
        free_spaces = env.grid == 0
        self.belief[free_spaces] = 1.0 / np.sum(free_spaces)

        # Motion model parameters
        self.motion_noise = 0.2  # Probability of failing to execute action

        # Measurement model parameters
        self.measurement_noise = 0.5  # Probability of incorrect sensor reading
        self.measurement_tolerance = 1.0  # Distance tolerance for matching readings

    def predict(self, action: int):
        """
        Implement the Bayes Filter prediction step.

        This method implements the prediction step of the Bayes filter by applying
        the motion model to update beliefs about the robot's position. The motion model
        accounts for uncertainty in the robot's heading and possibility of failed actions.

        Parameters:
            action (int): 0 (forward), 1 (turn right), 2 (turn left)
        """
        # Create a new belief array to store updated beliefs
        new_belief = np.zeros_like(self.belief)
        
        # Define movement directions: right, up, left, down
        moves = [(0, 1), (-1, 0), (0, -1), (1, 0)]
        
        # For each cell in the grid
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                # Skip if this cell has zero belief
                if self.belief[i, j] == 0:
                    continue
                
                # Skip if this cell is an obstacle
                if self.env.grid[i, j] == 1:
                    continue
                
                if action == 0:  # Forward action
                    # Consider all possible headings (uniform distribution)
                    for heading in range(4):
                        # Calculate next position based on heading
                        move = moves[heading]
                        next_i = i + move[0]
                        next_j = j + move[1]
                        
                        # Check if move is valid (in bounds and not obstacle)
                        if (0 <= next_i < self.grid_size[0] and 
                            0 <= next_j < self.grid_size[1] and 
                            self.env.grid[next_i, next_j] == 0):
                            # Successful move: robot moves to next position
                            new_belief[next_i, next_j] += (
                                self.belief[i, j] * 0.25 * (1 - self.motion_noise)
                            )
                            # Failed move: robot stays in current position
                            new_belief[i, j] += (
                                self.belief[i, j] * 0.25 * self.motion_noise
                            )
                        else:
                            # Move is invalid, robot must stay in current position
                            new_belief[i, j] += self.belief[i, j] * 0.25
                
                else:  # Turn action (turn right or turn left)
                    # Turning doesn't change position, only heading
                    new_belief[i, j] += self.belief[i, j]
        
        # Normalize the belief
        belief_sum = np.sum(new_belief)
        if belief_sum > 0:
            self.belief = new_belief / belief_sum
        else:
            self.belief = new_belief

    def update(self, readings: np.ndarray):
        """
        Implement the Bayes Filter update step.

        This method implements the update step of the Bayes filter using sensor
        readings. It updates beliefs based on how well the actual readings match
        the expected readings for each possible position and heading.

        Parameters:
            readings (np.ndarray): Array of sensor readings (distances) in each direction
        """
        # Create a likelihood array
        likelihood = np.ones_like(self.belief)
        
        # For each free cell in the grid
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                # Skip obstacles
                if self.env.grid[i, j] == 1:
                    likelihood[i, j] = 0
                    continue
                
                # Calculate likelihood by averaging over all possible headings
                total_likelihood = 0.0
                
                for heading in range(4):
                    # Get expected readings for this position and heading
                    expected_readings = self._get_expected_readings((i, j), heading)
                    
                    # Calculate likelihood for this heading
                    heading_likelihood = 1.0
                    
                    for k in range(len(readings)):
                        diff = abs(readings[k] - expected_readings[k])
                        
                        if diff < self.measurement_tolerance:
                            # Good match
                            heading_likelihood *= (1 - self.measurement_noise)
                        else:
                            # Poor match - use scaled noise
                            heading_likelihood *= self.measurement_noise * (1.0 / (1.0 + diff))
                    
                    # Add this heading's contribution (uniform over headings)
                    total_likelihood += heading_likelihood * 0.25
                
                likelihood[i, j] = total_likelihood
        
        # Update belief by multiplying with likelihood
        self.belief = self.belief * likelihood
        
        # Normalize
        belief_sum = np.sum(self.belief)
        if belief_sum > 0:
            self.belief = self.belief / belief_sum

    def _get_expected_readings(self, pos: Tuple[int, int], heading: int) -> np.ndarray:
        """Get expected sensor readings for a given position and heading."""
        readings = np.zeros(self.env.n_beams)
        moves = [(0, 1), (-1, 0), (0, -1), (1, 0)]  # right, up, left, down

        # For each beam
        for i in range(self.env.n_beams):
            beam_dir = (heading + i) % 4
            move = moves[beam_dir]

            # Cast ray until hitting obstacle or boundary
            curr_pos = list(pos)
            distance = 0

            while True:
                curr_pos[0] += move[0]
                curr_pos[1] += move[1]
                distance += 1

                # Check if out of bounds
                if not (
                    0 <= curr_pos[0] < self.grid_size[0]
                    and 0 <= curr_pos[1] < self.grid_size[1]
                ):
                    break

                # Check if hit obstacle
                if self.env.grid[curr_pos[0], curr_pos[1]] == 1:
                    break

            readings[i] = distance

        return readings

    def get_most_likely_state(self) -> Tuple[int, int]:
        """Return the most likely state (position) based on current belief."""
        idx = np.argmax(self.belief)
        return (idx // self.grid_size[1], idx % self.grid_size[1])

    def get_belief(self) -> np.ndarray:
        """Return the current belief state."""
        return self.belief.copy()