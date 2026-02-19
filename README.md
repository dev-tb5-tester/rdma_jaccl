## Environment

- Hardware: Apple M4 Max (rank_0) + Apple M4 Pro (rank_1), connected via Thunderbolt 5
- macOS: 26.3
- Python: 3.11
- RDMA: enabled via recovery mode (`rdma_ctl enable`)
- Attached are the ibv_devices of the two systems `ibv_devices_macbook.txt` and `ibv_devices_studio.txt`

## How to reproduce

### 1. Create conda env with dependencies on each node
```bash
conda create -n test python=3.11 graphviz -c conda-forge
conda activate test
pip install -r requirements.txt
```

### 2. Verify hardware setup for jaccl with rdma on two nodes
```bash
mlx.distributed_config --verbose \
     --hosts rank_0,rank_1 \
     --over thunderbolt --dot | dot -Tpng | open -f -a Preview
```
> output:
```
[INFO] Checking for ssh access for rank_0, rank_1 
[INFO] Preparing for communication over thunderbolt 
[INFO] Getting connectivity from rank_0 
[INFO] Getting connectivity from rank_1 
[INFO] Getting interface names from rank_0 
[INFO] Getting interface names from rank_1 
```

> cluster topology

![Topology](./topology.png)

### 3. Use autosetup to create hostfile
Note on my network this will map to `192.168.50.20` for rank_0 and `192.168.50.31` for rank_1, this will differ for any setup:
```bash
mlx.distributed_config --verbose \
     --hosts rank_0,rank_1 \
     --over thunderbolt --backend jaccl \
     --auto-setup --output hosts_jaccl.json
```

output:
```
[INFO] Checking for ssh access for rank_0, rank_1 
[INFO] Preparing for communication over thunderbolt 
[INFO] Getting connectivity from rank_0 
[INFO] Getting connectivity from rank_1 
[INFO] Getting interface names from rank_0 
[INFO] Getting interface names from rank_1 
[INFO] Checking that rank_0 supports RDMA 
[INFO] Checking that rank_1 supports RDMA 
[INFO] Prepare a jaccl hostfile 
[INFO] Getting the ip from rank_0 
[INFO] Getting the ip from rank_1 
Running auto setup for rank_0
[INFO] ssh rank_0 'sudo ifconfig bridge0 down ; sudo ifconfig en5 inet 192.168.0.1 netmask 255.255.255.252 ; sudo route change 192.168.0.2 -interface en5' 
change host 192.168.0.2: gateway en5

Running auto setup for rank_1
[INFO] ssh rank_1 'sudo ifconfig bridge0 down ; sudo ifconfig en3 inet 192.168.0.2 netmask 255.255.255.252 ; sudo route change 192.168.0.1 -interface en3' 
change host 192.168.0.1: gateway en3
```

### 4. Verify setup with simple connection
```bash
mlx.launch \
    --hostfile hosts_jaccl.json \
    --backend jaccl \
    --env MLX_METAL_FAST_SYNCH=1 \
    python3 test_connection.py
```

> output:
```
0 array([2, 2, 2, ..., 2, 2, 2], dtype=float32)
1 array([2, 2, 2, ..., 2, 2, 2], dtype=float32)
```

### 5. Test send/recv on JACCL without barrier — `test_fail.py`

A consecutive `send`/`recv` with different shapes (and this is the key) provides either wrong results or hang the system. In `test_fail.py` I send via rank_0 a count `(1,)` then a payload `(5,)`. Rank_1 **may receive both or hang after the first send** - this behavior is **random** on JACCL. If it does not hang the results are wrong.

```bash
mlx.launch \
    --hostfile hosts_jaccl.json \
    --backend jaccl \
    --env MLX_METAL_FAST_SYNCH=1 \
    python3 test_fail.py
```

> output (wrong results or hang after the first send):
```
[rank 0] count=5, payload=[1, 2, 3, 4, 5]
[rank 1] count=5, payload=[5]
AssertionError: expected [1,2,3,4,5], got [5]
```

Ring backend always passes:
```bash
mlx.launch \
    --hostfile hosts_ring.json \
    --backend ring \
    python3 test_fail.py
```

> output:
```
[rank 0] count=5, payload=[1, 2, 3, 4, 5]
[rank 1] count=5, payload=[1, 2, 3, 4, 5]
```

### 6. Adding an `all_sum` barrier seem to fix it — `test_pass.py`

As suggested in other bugs, I tried add a pre-barrier to the exchange with an `all_sum`. It seems that the JACCL send/recv work, but this is not a reliable fix for more complex exchanges. Maybe there is a **race condition** when ranks reach send/recv at different times?

```bash
mlx.launch \
    --hostfile hosts_jaccl.json \
    --backend jaccl \
    --env MLX_METAL_FAST_SYNCH=1 \
    python3 test_pass.py
```

> output correct:
```
[rank 0] all_sum: array([2, 2, 2, ..., 2, 2, 2], dtype=float32)
[rank 1] all_sum: array([2, 2, 2, ..., 2, 2, 2], dtype=float32)
[rank 0] count=5, payload=[1, 2, 3, 4, 5]
[rank 1] count=5, payload=[1, 2, 3, 4, 5]
```

Note that ring backend always passes with or without the barrier:
```bash
mlx.launch \
    --hostfile hosts_ring.json \
    --backend ring \
    python3 test_pass.py
```

> output:
```
[rank 0] all_sum: array([2, 2, 2, ..., 2, 2, 2], dtype=float32)
[rank 1] all_sum: array([2, 2, 2, ..., 2, 2, 2], dtype=float32)
[rank 0] count=5, payload=[1, 2, 3, 4, 5]
[rank 1] count=5, payload=[1, 2, 3, 4, 5]
```
