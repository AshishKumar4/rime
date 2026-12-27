"""Run independent distributed JAX clients against the same host plugin.

    python jax_processes.py target/release/librime_pjrt_host.so
"""

import os
import socket
import subprocess
import sys


def worker(library, endpoint, process):
    os.environ["PJRT_NAMES_AND_LIBRARY_PATHS"] = f"rime_host:{os.path.abspath(library)}"
    os.environ["JAX_PLATFORMS"] = "rime_host,cpu"

    import jax
    import numpy as np
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    jax.distributed.initialize(coordinator_address=endpoint, num_processes=2, process_id=process)
    try:
        devices = jax.devices("rime_host")
        assert jax.process_index("rime_host") == process
        assert [d.process_index for d in devices] == [0, 1]
        assert jax.local_devices(backend="rime_host") == [devices[process]]
        local = devices[process]
        assert local.local_hardware_id == 0
        mesh = Mesh(np.array(devices[::-1]), ("d",))
        sharding = NamedSharding(mesh, P("d"))

        # The constants differ by process. No rank needs the other
        # client's executable for an elementwise shard-local update.
        @jax.jit
        @jax.shard_map(mesh=mesh, in_specs=P("d"), out_specs=P("d"), check_vma=False)
        def local_bias(x):
            return x + (2 * process + 1)

        @jax.jit
        @jax.shard_map(mesh=mesh, in_specs=P("d"), out_specs=(P("d"), P()), check_vma=False)
        def exchange(x):
            value = x + lax.axis_index("d")
            return lax.ppermute(value, "d", [(0, 1), (1, 0)]), lax.psum(value, "d")

        for step in (1, 3, 9):
            a = np.arange(16, dtype=np.int32) * step
            x = jax.make_array_from_callback(a.shape, sharding, lambda index: a[index])
            received, total = exchange(local_bias(x))
            rank = 1 - process
            expected = np.split(a, 2)
            np.testing.assert_array_equal(received.addressable_data(0), expected[1 - rank] + 2 + rank)
            np.testing.assert_array_equal(total.addressable_data(0), expected[0] + expected[1] + 5)
        print(f"Process {process} completed three global assignments", flush=True)
    finally:
        jax.distributed.shutdown()


def launch(library):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = f"127.0.0.1:{sock.getsockname()[1]}"
    with subprocess.Popen([sys.executable, __file__, library, endpoint, "0"]) as first:
        try:
            subprocess.run([sys.executable, __file__, library, endpoint, "1"], check=True)
        except BaseException:
            first.terminate()
            raise
    if first.returncode:
        raise subprocess.CalledProcessError(first.returncode, first.args)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        launch(sys.argv[1])
    else:
        worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
