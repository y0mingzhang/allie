"""The sharded experts' traffic (model.shard) through host memory that the node's ranks share, by the GPUs' copy engines
(train.trainer --shard-host): no NCCL kernel runs, and streams wait for one another across ranks on counters there.

publish: this rank's experts into an image of them all; fetch: a layer's whole experts from it.
exchange: every rank's grads of the others' experts into one of its SLOTS buffers, which they read."""

import ctypes
import mmap
import os
import uuid

import torch
import torch.distributed as dist

SLOTS = 3
PUBLISHED, SENT, READ = range(3)  # counters: layers published, grads sent, grads read


def check(code):
    assert code == 0, f"CUDA error {code}"


def shared(nbytes):
    """So many zero bytes that every rank maps, pinned."""
    name = [f"/dev/shm/allie-{uuid.uuid4().hex}"]
    dist.broadcast_object_list(name)
    if dist.get_rank() == 0:
        with open(name[0], "wb") as f:
            f.truncate(nbytes)
    dist.barrier()
    with open(name[0], "r+b") as f:
        memory = mmap.mmap(f.fileno(), nbytes)
    dist.barrier()
    if dist.get_rank() == 0:
        os.unlink(name[0])
    t = torch.frombuffer(memory, dtype=torch.uint8)
    check(int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, 0)))
    return t


@torch.compile(dynamic=False, fullgraph=True)
def mean(mine, others, out):
    out.copy_((mine.float() + others.float().sum(0)) / (len(others) + 1))


class Link:
    def __init__(self, layers):
        """layers: every rank's (up, down) shards, [(experts of one rank, ...)], all alike"""
        self.layers, self.world, self.rank = layers, dist.get_world_size(), dist.get_rank()
        n = len(layers[0][0])
        self.n, self.mine = n, slice(self.rank * n, (self.rank + 1) * n)
        self.rest = [s for s in (slice(0, self.mine.start), slice(self.mine.stop, n * self.world)) if s.start < s.stop]
        self.others = [r for r in range(self.world) if r != self.rank]
        shapes = [(n * self.world, *p.shape[1:]) for p in layers[0]]
        assert all(p.shape[1:] == s[1:] and p.dtype == torch.bfloat16 for ps in layers for p, s in zip(ps, shapes))
        new = lambda n, *dims: torch.empty(n, *dims, dtype=torch.bfloat16, device=layers[0][0].device)  # noqa: E731
        self.whole = [[new(*s) for s in shapes] for _ in layers]
        self.grads = [[new(n, *s[1:]) for s in shapes] for _ in layers]
        self.got = [new(self.world - 1, n, *s[1:]) for s in shapes]
        size = sum(t.nbytes for t in self.whole[0])
        host = shared(4096 + size * (len(layers) + self.world * SLOTS))

        def view(k):
            return [
                t.view(torch.bfloat16).view(s)
                for t, s in zip(host[4096 + k * size :][:size].split([t.nbytes for t in self.whole[0]]), shapes)
            ]

        self.image = [view(i) for i in range(len(layers))]
        self.slots = [[view(len(layers) + r * SLOTS + i) for i in range(SLOTS)] for r in range(self.world)]
        self.cuda, self.flags = ctypes.CDLL("libcuda.so.1"), ctypes.c_uint64()
        pointer = ctypes.c_void_p(host.data_ptr())
        check(self.cuda.cuMemHostGetDevicePointer_v2(ctypes.byref(self.flags), pointer, 0))
        self.to, self.fro = torch.cuda.Stream(), torch.cuda.Stream()  # to the host, from it
        self.version, self.count = -1, 0
        dist.barrier()

    def at(self, stream, counter, rank, value, call):
        address = ctypes.c_uint64(self.flags.value + 64 * (3 * rank + counter))
        check(call(ctypes.c_void_p(stream.cuda_stream), address, ctypes.c_uint32(value & 0xFFFFFFFF), 0))

    def mark(self, stream, counter, value):
        self.at(stream, counter, self.rank, value, self.cuda.cuStreamWriteValue32_v2)

    def until(self, stream, counter, value, ranks):
        for r in ranks:
            self.at(stream, counter, r, value, self.cuda.cuStreamWaitValue32_v2)  # at least value

    @torch.no_grad()
    def publish(self):
        self.version += 1
        self.to.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.to):
            for i, ps in enumerate(self.layers):
                for h, p in zip(self.image[i], ps):
                    h[self.mine].copy_(p, non_blocking=True)
                self.mark(self.to, PUBLISHED, self.version * len(self.layers) + i + 1)

    @torch.no_grad()
    def fetch(self, i):
        """What to wait for, and the layer's whole experts then: once every rank, this one too, has published them, so no
        longer reads the last."""
        with torch.cuda.stream(self.fro):
            self.until(self.fro, PUBLISHED, self.version * len(self.layers) + i + 1, range(self.world))
            for t, h, p in zip(self.whole[i], self.image[i], self.layers[i]):
                t[self.mine].copy_(p)
                for rows in self.rest:
                    t[rows].copy_(h[rows], non_blocking=True)
        return [self.fro.record_event()], *self.whole[i]

    @torch.no_grad()
    def exchange(self, i, fulls):
        """The grads of the layer's whole experts averaged over ranks: what to wait for, and this rank's shards' then."""
        here, n, k = torch.cuda.current_stream().record_event(), self.count + 1, self.count % SLOTS
        self.count = n
        with torch.cuda.stream(self.to):
            self.to.wait_event(here)
            self.until(self.to, READ, n - SLOTS, self.others)
            for h, g in zip(self.slots[self.rank][k], fulls):
                for rows in self.rest:
                    h[rows].copy_(g[rows], non_blocking=True)
            self.mark(self.to, SENT, n)
        with torch.cuda.stream(self.fro):
            self.fro.wait_event(here)
            self.until(self.fro, SENT, n, self.others)
            for j, got in enumerate(self.got):
                for t, r in zip(got, self.others):
                    t.copy_(self.slots[r][k][j][self.mine], non_blocking=True)
            self.mark(self.fro, READ, n)
            for g, got, out in zip(fulls, self.got, self.grads[i]):
                mean(g[self.mine], got, out)
        return [self.to.record_event(), self.fro.record_event()], self.grads[i]
