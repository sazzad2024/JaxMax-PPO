import os
os.environ["CHEX_DISABLE_ASSERTIONS"] = "1"
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import waymax
import waymax.dataloader
from waymax import config

# Force numpy to print entire arrays without truncating them with "..."
np.set_printoptions(threshold=np.inf, linewidth=200)

def dump_dataset():
    dataset_path = "/mnt/c/Users/aalam23/Documents/My Code/WaymoSim/waymo_sample.tfrecord"
    
    dataset_config = config.DatasetConfig(
        path=dataset_path,
        max_num_objects=32, 
        num_shards=1,
    )
    
    # Load the generator and grab the first scene
    dataset_iter = waymax.dataloader.simulator_state_generator(dataset_config)
    scene = next(dataset_iter)
    
    output_file = "full_scene_dump.txt"
    print(f"Dumping the entire mathematical data of the scene to {output_file}...")
    
    with open(output_file, "w") as f:
        f.write("=== WAYMAX SCENARIO FULL DATA DUMP ===\n\n")
        
        f.write("--- 1. THE SELF DRIVING CAR (SDC) TRAJECTORY (X, Y GPS Coordinates) ---\n")
        sdc_index = scene.object_metadata.is_sdc.argmax()
        f.write(f"Shape: (91 frames, 2 coordinates)\n")
        f.write(str(np.array(scene.sim_trajectory.xy[sdc_index, :, :])) + "\n\n")
        
        f.write("--- 2. THE SDC VELOCITY (X, Y in meters/second) ---\n")
        f.write(f"Shape: (91 frames, 2 velocity vectors)\n")
        f.write(str(np.array(scene.sim_trajectory.vel_xy[sdc_index, :, :])) + "\n\n")

        f.write("--- 3. ALL OTHER 31 CARS TRAJECTORIES (X,Y) ---\n")
        f.write(f"Shape: (31 cars, 91 frames, 2 coordinates)\n")
        # Exclude the SDC index
        other_cars_mask = np.ones(32, dtype=bool)
        other_cars_mask[sdc_index] = False
        f.write(str(np.array(scene.sim_trajectory.xy[other_cars_mask, :, :])) + "\n\n")

        f.write("--- 4. TRAFFIC LIGHT STATES ACROSS 91 FRAMES ---\n")
        f.write("State Enums: 0=Unknown, 1=Arrow Stop, 2=Arrow Caution, 3=Arrow Go, 4=Stop, 5=Caution, 6=Go, 7=Flashing Stop, 8=Flashing Caution\n")
        f.write(f"Shape: (16 traffic light bulbs, 91 frames)\n")
        f.write(str(np.array(scene.log_traffic_light.state)) + "\n\n")
        
        f.write("--- 5. MAP ROADGRAPH POINTS (Shrunk to first 500 points for file size) ---\n")
        f.write(f"Original Shape: (30000, 2 coordinates)\n")
        f.write(str(np.array(scene.roadgraph_points.xy[:500, :])) + "\n\n")

    print(f"Successfully wrote all raw data to {output_file}!")

if __name__ == "__main__":
    dump_dataset()
