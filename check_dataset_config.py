import waymax.config as config
import dataclasses
for f in dataclasses.fields(config.DatasetConfig):
    print(f.name, f.type)
