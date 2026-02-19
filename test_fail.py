import mlx.core as mx

world = mx.distributed.init()
rank = world.rank()
size = world.size()
assert size == 2, f"Test this with 2 ranks, current group size = {size}"

# send/recv count and payload fails on jaccl (works on ring backend)
if rank == 0:
    payload = [1, 2, 3, 4, 5]
    count = len(payload)
    mx.eval(mx.distributed.send(mx.array([count], dtype=mx.int32), 1, group=world, stream=mx.cpu))
    mx.eval(mx.distributed.send(mx.array(payload, dtype=mx.int32), 1, group=world, stream=mx.cpu))
    print(f"[rank {rank}] count={count}, payload={payload}")
else:
    count = mx.distributed.recv((1,), mx.int32, 0, group=world, stream=mx.cpu)
    mx.eval(count)
    n = int(count.item())
    payload = mx.distributed.recv((n,), mx.int32, 0, group=world, stream=mx.cpu)
    mx.eval(payload)
    print(f"[rank {rank}] count={n}, payload={payload.tolist()}")
    assert payload.tolist() == [1, 2, 3, 4, 5], f"expected [1,2,3,4,5], got {payload.tolist()}"