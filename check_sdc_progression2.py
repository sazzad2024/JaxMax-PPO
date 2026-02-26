import waymax
import waymax.dataloader
from waymax import config
import os

os.environ["CHEX_DISABLE_ASSERTIONS"] = "1"
dataset_path = "/mnt/c/Users/aalam23/Documents/My Code/WaymoSim/training_tfexample.tfrecord-00000-of-01000"
dataset_config = config.DatasetConfig(
    path=dataset_path,
    max_num_objects=32,
    num_shards=1,
    include_sdc_paths=True,
    num_paths=5,
    num_points_per_path=100
)
dataset_iter = waymax.dataloader.simulator_state_generator(dataset_config)
scene = next(dataset_iter)
print("Has sdc_paths?", scene.sdc_paths is not None)
try:
    import jax
    from waymax.rewards import linear_combination_reward
    reward_config = waymax.config.LinearCombinationRewardConfig(
        rewards={"sdc_progression": 1.0},
    )
    metric = linear_combination_reward.LinearCombinationReward(reward_config)
    res = metric.compute(scene, None, scene.object_metadata.is_valid[..., 0] & scene.object_metadata.is_sdc[..., 0])
    print("Computed successful!")
except Exception as e:
    print("Error:", e)
