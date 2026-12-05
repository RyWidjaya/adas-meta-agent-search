"""Run one candidate in a child process and report its answer or failure.

This bounds hangs and ordinary crashes; it is not a secure Python sandbox.
"""

import ast
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
from time import monotonic


@dataclass(frozen=True)
class CandidateResult:
    response: str | None
    error: str | None
    timed_out: bool








class _WorkerLLM:
    def __init__(self, connection):
        self.connection = connection

    def complete(self, system_prompt, user_prompt, *, temperature=0.0, max_output_tokens=800,):

        request = {
            "type": "llm_request",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }

        self.connection.send(request)
        response = self.connection.recv()
        return response


def _worker_main(code, task, child_connection: Connection):
    """Execute candidate code in the child and send one result to the parent."""
    try:


        namespace = {"llm": _WorkerLLM(child_connection)}
        exec(code, namespace)
        forward_func = namespace.get("forward")

        if not callable(forward_func):
            raise TypeError("Candidate code must define a callable forward(task)")

        response = forward_func(task)






        if not isinstance(response, str):
            raise TypeError("forward(task) must return a string")


        child_connection.send(CandidateResult(response, None, False))

    except Exception as exc:


        child_connection.send(CandidateResult(None, f"{type(exc).__name__}: {exc}", False))
    finally:
        child_connection.close()



def run_candidate(code, task, llm, timeout_seconds):
    """Start the worker, wait up to the timeout, and return its result.

    llm is the real client in the parent. It handles the child's model-call
    requests; the child receives only the _WorkerLLM proxy.
    """
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")


    try:
        ast.parse(code)
    except SyntaxError as exc:
        return CandidateResult(None, f"SyntaxError: {exc}", False)


    context = get_context("spawn")
    parent_connection, child_connection = context.Pipe(duplex=True)


    process = context.Process(target=_worker_main, args=(code, task, child_connection))
    try:
        deadline = monotonic() + timeout_seconds
        process.start()
        child_connection.close()



        while True:
            remaining = max(0.0, deadline - monotonic())
            if not parent_connection.poll(remaining):
                return CandidateResult(None, f"Timed out after {timeout_seconds} seconds", True)

            try:
                message = parent_connection.recv()
            except EOFError:
                return CandidateResult(None, "Worker exited without returning a result", False)


            if isinstance(message, CandidateResult):
                return message






            if isinstance(message, dict) and message.get("type") == "llm_request":

                model_response = llm.complete(system_prompt=message["system_prompt"],
                                             user_prompt=message["user_prompt"],
                                             temperature=message["temperature"],
                                             max_output_tokens=message["max_output_tokens"])


                parent_connection.send(model_response)

            else:
                return CandidateResult(None, "Unexpected worker message", False)


    finally:

        parent_connection.close()
        child_connection.close()
        if process.pid is not None:
            process.join(timeout=0.2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join()
