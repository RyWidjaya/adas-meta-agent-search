"""Run one candidate in a child process and report its answer or failure.

This bounds hangs and ordinary crashes; it is not a secure Python sandbox.
"""

import ast
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
from time import monotonic

# One return shape covers success, an error, and a timeout.
@dataclass(frozen=True)
class CandidateResult:
    response: str | None
    error: str | None
    timed_out: bool


# CHILD: candidate code's llm.complete(...) calls _WorkerLLM.complete below.
# This proxy sends model-call arguments through the pipe and waits for a reply.
# PARENT: run_candidate uses its real llm.complete(...) to make the API call.
# The method names match so candidates can use the same interface as seed agents.


class _WorkerLLM:
    def __init__(self, connection):
        self.connection = connection  # Child's end of the pipe.

    def complete(self, system_prompt, user_prompt, *, temperature=0.0, max_output_tokens=800,):
        # collects everything the parent needs to make one model call
        request = {
            "type": "llm_request",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }

        self.connection.send(request)  # Child -> parent: no API call happens here.
        response = self.connection.recv()  # Parent -> child: real client's LLMResponse.
        return response  # Candidate's forward(task) continues with this reply.

# child function to execute the code
def _worker_main(code, task, child_connection: Connection):
    """Execute candidate code in the child and send one result to the parent."""
    try:
        # exec adds top-level definitions, including forward, to this dictionary.
        # stores the forward function in the dict which we can execute
        namespace = {"llm": _WorkerLLM(child_connection)}  # "llm" is the child proxy.
        exec(code, namespace)
        forward_func = namespace.get("forward") # retrieve func from the dict

        if not callable(forward_func):
            raise TypeError("Candidate code must define a callable forward(task)")

        response = forward_func(task)  # Run the full candidate workflow; get its final answer.
        # Every time forward calls llm.complete(), _WorkerLLM puts that call's arguments in a dictionary and sends it to the parent.
        # Here llm refers to an _WorkerLLM instance, so the call goes through the child proxy instead of directly to the API.
        # In this candidate code, namespace binds "llm" to the _WorkerLLM(child_connection) instance.
        # The parent makes the real API call and sends its reply back to forward.
        # response holds the final answer returned by the whole forward workflow.

        if not isinstance(response, str):
            raise TypeError("forward(task) must return a string")

        # sends the full object created from the response to the parent
        child_connection.send(CandidateResult(response, None, False))

    except Exception as exc:
        # sends the result to the parent (run_candidate)
        # this way we have 2 separate processes and if the child fails it does not influence the parent
        try:
            child_connection.send(CandidateResult(None, f"{type(exc).__name__}: {exc}", False))
        except (BrokenPipeError, EOFError, OSError):
            pass  # The parent may have closed the pipe after a limit or timeout.
    finally:
        child_connection.close()


# executes the child function, initialises the processes and returns the CandidateResult object
def run_candidate(code, task, llm, timeout_seconds, max_llm_calls=8):
    """Start the worker, wait up to the timeout, and return its result.

    llm is the real client in the parent. It handles the child's model-call
    requests; the child receives only the _WorkerLLM proxy.
    """
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    # A syntax error can be reported before starting a child process.
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return CandidateResult(None, f"SyntaxError: {exc}", False)

    # Must have at least 1 llm call as the maximum
    if max_llm_calls <= 0:
        raise ValueError("max_llm_calls must be at least 1")

    # The two-way pipe carries model-call requests, replies, and the final result.
    context = get_context("spawn")
    parent_connection, child_connection = context.Pipe(duplex=True) # establishes the pipe connection

    # creates the child process and prepares it
    process = context.Process(target=_worker_main, args=(code, task, child_connection))

    try:
        deadline = monotonic() + timeout_seconds
        process.start() # Launches the child process (runs the function as a separate process)
        child_connection.close()  # The parent does not send on the child's end.

        counter = 0 # keep track of number of llm calls
                    # safety limit against repeated API calls

        # A candidate may request several LLM calls before its final answer.
        # Keep receiving messages until it sends a CandidateResult or times out.
        while True:
            remaining = max(0.0, deadline - monotonic())
            if not parent_connection.poll(remaining):
                return CandidateResult(None, f"Timed out after {timeout_seconds} seconds", True)

            try:
                message = parent_connection.recv()
            except EOFError:
                return CandidateResult(None, "Worker exited without returning a result", False)

            # if a CandidateResult object is returned then we want to return it
            if isinstance(message, CandidateResult):
                return message

            # Handle an "llm_request" dictionary and reply to the child.
            # for each llm.complete() run, _WorkerLLM creates and sends a separate request dict for that call
            # in the parent loop, use the request's arguments to call the real llm.complete()
            # and then send the real LLMResponse back to the child, then keep listening

            if isinstance(message, dict) and message.get("type") == "llm_request":

                # check if the current number of calls performed is >= max_llm_calls so far
                # prevents the number of api calls from exceeding the maximum allowed
                if counter >= max_llm_calls:
                    return CandidateResult(None, "model-call limit exceeded", False)

                # makes the api call
                model_response = llm.complete(system_prompt=message["system_prompt"],
                                             user_prompt=message["user_prompt"],
                                             temperature=message["temperature"],
                                             max_output_tokens=message["max_output_tokens"])

                # increment the counter for each llm api call
                counter += 1

                # sends the response back to the child
                parent_connection.send(model_response)

            else:
                return CandidateResult(None, "Unexpected worker message", False)


    finally:
        # terminate the connection once complete
        parent_connection.close() # close the pipe endpoints
        child_connection.close()
        if process.pid is not None:
            process.join(timeout=0.2) # wait for the child to exit on its own
            if process.is_alive():
                process.terminate() # stop a worker that did not exit
                process.join(timeout=1.0)
            if process.is_alive():
                process.kill() # if it still has not stopped, kill() forces it to stop
                process.join()


# Workflow recap for one candidate on one task:
# 1. run_candidate starts _worker_main in a child process with code, task, and
#    child_connection. The parent keeps parent_connection and the real LLM client.
# 2. The child executes code with "llm" bound to _WorkerLLM(child_connection),
#    then calls the candidate's forward(task).
# 3. Each llm.complete(...) inside forward calls the child proxy. The method's
#    arguments become a request dict, which child_connection sends to the parent.
#    The child waits at recv() for the reply.
# 4. The parent receives that dict, checks the call limit, and passes its values
#    to the real client's complete(). In a live run, that client makes the API call.
# 5. parent_connection sends the LLMResponse back. The child's recv() returns it
#    to forward, which may make more calls before returning one final string.
# 6. The child sends that final string in a CandidateResult. The parent returns
#    the result; grading happens later, outside this runner.
# A timeout or call limit makes the parent stop the child during cleanup.
