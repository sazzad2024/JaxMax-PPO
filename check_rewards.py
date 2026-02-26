import waymax
from waymax import config
print("Available reward keys typically used in LinearCombinationRewardConfig:")
# The config is a dataclass, let's look at its definition if possible
import dataclasses
for f in dataclasses.fields(config.LinearCombinationRewardConfig):
    print(f.name, f.type)
