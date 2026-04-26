from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32


iris = Entity(
    name="iris",
    join_keys=["iris_id"],
    description="Iris flower entity",
)

iris_source = FileSource(
    path="data/iris_features.parquet",
    timestamp_field="event_timestamp",
)

iris_features = FeatureView(
    name="iris_features",
    entities=[iris],
    ttl=timedelta(days=1),
    schema=[
        Field(name="sepal_length", dtype=Float32),
        Field(name="sepal_width", dtype=Float32),
        Field(name="petal_length", dtype=Float32),
        Field(name="petal_width", dtype=Float32),
    ],
    online=True,
    source=iris_source,
)