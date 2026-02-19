import mlx.core as mx

x = mx.ones(10)
world = mx.distributed.init()
if world.size() > 1:
    x = mx.distributed.all_sum(x)
print(world.rank(), x)