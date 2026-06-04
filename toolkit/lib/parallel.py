import os

from joblib import Parallel, delayed
from learnware.utils import allocate_cuda_idx
from loguru import logger
from tqdm import tqdm


def init_thread_limits(n_threads: int = 4):
    """Initialize thread limits for common BLAS libraries to prevent over-subscription."""
    threads_str = str(n_threads)
    os.environ["OMP_NUM_THREADS"] = threads_str
    os.environ["MKL_NUM_THREADS"] = threads_str
    os.environ["OPENBLAS_NUM_THREADS"] = threads_str
    os.environ["NUMEXPR_NUM_THREADS"] = threads_str
    os.environ["VECLIB_MAXIMUM_THREADS"] = threads_str


def get_cuda_idx(cuda_idxs: list[int] | None) -> int:
    """Get single CUDA index: auto-allocate if None, else use first."""
    if cuda_idxs is None:
        return allocate_cuda_idx()
    return cuda_idxs[0]


def _execute_single_task_cpu_wrapper(task_arg, task_func, task_description, cuda_idx=None):
    """Module-level wrapper for CPU parallel execution (pickleable)."""
    try:
        # For high n_jobs, each worker should be single-threaded to avoid over-subscription
        init_thread_limits(n_threads=1)
        return task_func(task_arg, cuda_idx=cuda_idx)
    except Exception as e:
        logger.error(f"Failed to execute {task_description}: {e}")
        raise


def execute_parallel_or_serial(
    tasks: list,
    task_func: callable,
    n_jobs: int = 1,
    task_description: str = "task",
    timeout: int | None = None,
    cuda_idx: int | None = None,
    show_progress: bool = False,
) -> list:
    """Execute tasks in parallel or serially."""
    if len(tasks) == 1:
        return [task_func(tasks[0], cuda_idx=cuda_idx)]

    if n_jobs > 1:
        verbosity = 10 if show_progress else 0

        logger.debug(f"Starting Parallel execution: {len(tasks)} tasks with n_jobs={n_jobs} ({task_description})")
        results = Parallel(n_jobs=n_jobs, backend="loky", verbose=verbosity, timeout=timeout)(
            delayed(_execute_single_task_cpu_wrapper)(task, task_func, task_description, cuda_idx=cuda_idx)
            for task in tasks
        )
        return results
    else:
        task_iterator = tqdm(tasks, desc=task_description) if show_progress else tasks
        return [task_func(task_arg, cuda_idx=cuda_idx) for task_arg in task_iterator]
