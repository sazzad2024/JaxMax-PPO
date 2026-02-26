import os
os.environ["CHEX_DISABLE_ASSERTIONS"] = "1"
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import waymax
import waymax.dataloader
from waymax import config

def inspect_tfrecord():
    dataset_path = "/mnt/c/Users/aalam23/Documents/My Code/WaymoSim/waymo_sample.tfrecord"
    print(f"Loading Dataset from: {dataset_path}\n")

    dataset_config = config.DatasetConfig(
        path=dataset_path,
        max_num_objects=32, # Limit to 32 objects for readability
        num_shards=1,
    )
    
    # Load the generator
    dataset_iter = waymax.dataloader.simulator_state_generator(dataset_config)
    
    # Grab EXACTLY ONE scenario (scene)
    scene = next(dataset_iter)
    
    print("=== SCENARIO INFO ===")
    print(f"Total Timesteps (Frames): {scene.sim_trajectory.num_timesteps}")
    print(f"Total Objects Tracked: {scene.sim_trajectory.num_objects}")
    
    print("\n=== THE SELF-DRIVING CAR (SDC) ===")
    sdc_mask = scene.object_metadata.is_sdc
    sdc_index = sdc_mask.argmax()
    print(f"The SDC is at Index: {sdc_index}")
    
    # Let's look at the SDC's data at Frame 0 (Start) and Frame 90 (End)
    sdc_x_start = scene.sim_trajectory.xy[sdc_index, 0, 0]
    sdc_y_start = scene.sim_trajectory.xy[sdc_index, 0, 1]
    sdc_speed_start = scene.sim_trajectory.vel_xy[sdc_index, 0, :]
    
    sdc_x_end = scene.sim_trajectory.xy[sdc_index, 90, 0]
    sdc_y_end = scene.sim_trajectory.xy[sdc_index, 90, 1]
    sdc_speed_end = scene.sim_trajectory.vel_xy[sdc_index, 90, :]
    
    print(f"SDC GPS Location at Frame 0:  ({sdc_x_start:.2f}, {sdc_y_start:.2f})")
    print(f"SDC Velocity at Frame 0:      {sdc_speed_start}")
    print(f"SDC GPS Location at Frame 90: ({sdc_x_end:.2f}, {sdc_y_end:.2f})")
    print(f"SDC Velocity at Frame 90:     {sdc_speed_end}")
    
    print("\n=== OTHER OBJECTS (Indices 1-3) ===")
    for i in range(1, 4):
        is_valid = scene.object_metadata.is_valid[i]
        obj_type = scene.object_metadata.object_types[i]
        
        # In waymax, object_types are integers. 1 = Vehicle, 2 = Pedestrian, 3 = Cyclist
        type_str = "Unknown"
        if obj_type == 1: type_str = "Vehicle"
        elif obj_type == 2: type_str = "Pedestrian"
        elif obj_type == 3: type_str = "Cyclist"
            
        print(f"Object {i}:")
        print(f"  - Valid profile? {is_valid.sum()} active frames")
        print(f"  - Type: {type_str} (Code {obj_type})")
        print(f"  - Start Location: {scene.sim_trajectory.xy[i, 0, :]}")

    print("\n=== THE MAP / ROAD DATA ===")
    print(f"Number of road graph points: {scene.roadgraph_points.xy.shape}")
    print(f"Traffic Light Signals tracked: {scene.log_traffic_light.state.shape}")
    
if __name__ == "__main__":
    inspect_tfrecord()
