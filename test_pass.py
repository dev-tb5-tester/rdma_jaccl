import mlx.core as mx

world = mx.distributed.init()
rank = world.rank()
size = world.size()
assert size == 2, f"Test this with 2 ranks, current group size = {size}"

# step 1 - initial barrier to make this works on jacl
x = mx.distributed.all_sum(mx.ones(10), group=world, stream=mx.cpu)
mx.eval(x)
print(f"[rank {rank}] all_sum: {x}")

# step 2 - send/recv count and payload fails on jaccl without step 1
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