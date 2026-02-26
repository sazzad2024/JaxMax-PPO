import waymax.config as config
import pprint
print("Config dir:", dir(config))
print("Config vars:")
pprint.pprint(vars(config.LinearCombinationRewardConfig))
