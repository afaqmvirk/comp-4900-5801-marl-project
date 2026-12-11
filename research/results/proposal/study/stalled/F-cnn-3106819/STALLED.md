# F-cnn seed 3106819, first attempt: stalled

- Started 2026-12-04 20:55 EST with the other four F-cnn seeds; its last training row was written at 22:01:06 EST,
  at 8,200,192 of 8,388,608 steps. The other four seeds finished normally between 22:02 and 22:03.
- From then on the GPU sat at 0% utilization while one CPU core ran at 100%. Nothing was written for 55 minutes.
- The main thread's stack (gdb, attached and detached at 22:57) was stuck in a CUDA stream synchronization during a
  GPU-to-CPU scalar copy, waiting on a stream that never finished:
  `nvcuda!cuStreamSynchronize <- cudart64_12!cudaStreamSynchronize <- c10_cuda memcpy_and_sync <-
  torch_cuda at::native::_local_scalar_dense_cuda`.
  The Windows System log recorded no display-driver reset.
- The process was stopped at 22:57 EST. Its best validation area was 54.43% (checkpoint at 6,291,456 steps).
- The seed was rerun from the start, unchanged, through `python -m lunar.proposal_study train-all`. That rerun is
  the run in `runs/F-cnn/3106819`; this attempt is kept here and is not used in the analysis.
