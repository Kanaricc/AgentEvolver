# env_client.py
from time import sleep
import time
from typing import Any, Dict, List, Optional

import requests
from loguru import logger


# TODO This class actually has the ability to create multiple environments at the same time,
# but because the adaptation cost is high, it is written as a singleton,
# which is consistent with the logic of other modules.
class EnvClient:
    """
    Client for interacting with the env_sandbox router API.
    
    The new API uses a component-based architecture:
    - Create an environment with components via POST /create
    - Call tools on components via POST /{env_id}/{component_name}/call_tool
    - Destroy environment via DELETE /{env_id}
    
    Environments are globally shared across all instances. Once any instance
    creates an environment, all instances (existing and new) will use it.
    """
    
    _shared_env_id: Optional[str] = None
    _shared_component_name: Optional[str] = None

    def __init__(
        self,
        base_url: str = "http://localhost:8000/api/v1",
        timeout: float = 300.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Make a POST request to the API."""
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        try:
            response = requests.post(url, json=data, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"POST {url} failed: {e}, data: {data}")
            raise

    def _delete(self, endpoint: str) -> Dict[str, Any]:
        """Make a DELETE request to the API."""
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        try:
            response = requests.delete(url, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"DELETE {url} failed: {e}")
            raise

    def _call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """
        Call a tool on the current environment component.
        
        Requires create_env() to be called first to set env_id and component_name.
        """
        if not EnvClient._shared_env_id or not EnvClient._shared_component_name:
            raise RuntimeError("No environment created. Call create_env() first.")
        
        endpoint = f"{EnvClient._shared_env_id}/{EnvClient._shared_component_name}/call_tool"
        response = self._post(endpoint, {"tool_name": tool_name, "arguments": arguments})
        
        if response.get("status") == "failed":
            error_msg = response.get("error_msg", "Unknown error")
            raise RuntimeError(f"Tool {tool_name} failed: {error_msg}")
        
        outputs = response.get("outputs", [])
        if not outputs:
            return None
        
        first_output = outputs[0]
        if first_output.get("type") == "error":
            raise RuntimeError(f"Tool {tool_name} error: {first_output.get('content')}")
        
        return first_output.get("content")
    
    def _guess_and_create_env(self, env_type: str):
        if env_type == "appworld":
            return self.create_env("benchmark_appworld")
        elif env_type == "bfcl":
            return self.create_env("benchmark_bfcl")
        else:
            raise RuntimeError(f"No environment created before interacting. Failed to auto-guess environment type: {env_type}")
        

    def create_env(
        self,
        component_name: str,
        component_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Create a new environment with the specified component.
        
        This environment is globally shared across all EnvClient instances.
        If an environment has already been created, this method will raise an error.

        Args:
            component_name: Name of the component (e.g., "envservice").
            component_config: Configuration for the component.

        Returns:
            The environment ID.

        Raises:
            RuntimeError: If an environment has already been created or if creation fails.
        """
        if EnvClient._shared_env_id is not None:
            raise RuntimeError(
                f"Environment already exists with ID: {EnvClient._shared_env_id}. "
                f"Cannot create a new environment. Destroy the existing one first."
            )
        
        components = [{"name": component_name, "config": component_config or {}}]
        response = self._post("create", {"components": components})
        env_id = response.get("env_id")
        if not env_id:
            raise RuntimeError("Failed to create environment: no env_id returned")
        
        EnvClient._shared_env_id = env_id
        EnvClient._shared_component_name = component_name
        logger.info(f"Created globally shared environment: {env_id} with component: {component_name}")
        
        # TODO
        logger.info("waiting for env loading")
        time.sleep(30)
        return env_id

    def destroy_env(self) -> bool:
        """
        Destroy the globally shared environment.

        Returns:
            True if destruction was successful.
        """
        if not EnvClient._shared_env_id:
            raise RuntimeError("No environment to destroy.")
        
        response = self._delete(EnvClient._shared_env_id)
        success = response.get("status") == "destroyed"
        if success:
            logger.info(f"Destroyed globally shared environment: {EnvClient._shared_env_id}")
            EnvClient._shared_env_id = None
            EnvClient._shared_component_name = None
        return success

    def list_tools(self) -> List[Any]:
        """
        List available tools for the current environment component.

        Returns:
            List of tool definitions.
        """
        if not EnvClient._shared_env_id or not EnvClient._shared_component_name:
            raise RuntimeError("No environment created. Call create_env() first.")
        
        endpoint = f"{EnvClient._shared_env_id}/{EnvClient._shared_component_name}/list_tools"
        response = self._post(endpoint, {})
        if isinstance(response, list):
            return response
        return []

    def get_env_profile(
        self, env_type: str, split: str = "train", params: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Retrieves a list of task IDs based on the specified environment type, split, and optional parameters.

        Args:
            env_type: The type of the environment.
            split: The data split to use. Defaults to "train".
            params: Additional parameters for the request.

        Returns:
            A list of task IDs.
        """
        if not EnvClient._shared_env_id:
            self._guess_and_create_env(env_type)
        
        arguments: Dict[str, Any] = {"env_type": env_type, "split": split}
        if params:
            arguments["params"] = params
        logger.debug(f"get_env_profile split: {split}")
        return self._call_tool("get_env_profile", arguments)

    def get_tools_info(
        self,
        instance_id: str,
        messages: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """
        Retrieves information about the tools in a specific environment instance.

        Args:
            instance_id: The ID of the environment instance.
            messages: Additional messages to be sent with the request.
            params: Additional parameters to be sent with the request.

        Returns:
            The tools information data.
        """
        arguments: Dict[str, Any] = {"instance_id": instance_id}
        if messages:
            arguments["messages"] = messages
        if params:
            arguments["params"] = params
        return self._call_tool("get_tools_info", arguments)

    def create_instance(
        self,
        env_type: str,
        task_id: str,
        instance_id: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Creates an environment instance by sending a request to the API.

        Args:
            env_type: The type of the environment to be created.
            task_id: The unique identifier for the task.
            instance_id: The unique identifier for the instance.
            params: Additional parameters for the environment creation.

        Returns:
            The data containing information about the created instance.
        """
        if not EnvClient._shared_env_id:
            self._guess_and_create_env(env_type)
        
        arguments: Dict[str, Any] = {"env_type": env_type, "task_id": task_id}
        if instance_id:
            arguments["instance_id"] = instance_id
        if params:
            arguments["params"] = params
        return self._call_tool("create_instance", arguments)

    def step(
        self,
        instance_id: str,
        action: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Sends a request to the environment API to execute a step in the specified instance.

        Args:
            instance_id: The ID of the environment instance.
            action: The action to be performed.
            params: Additional parameters for the action.

        Returns:
            The data returned from the environment API after executing the step.
        """
        arguments: Dict[str, Any] = {"instance_id": instance_id}
        if action:
            arguments["action"] = action
        if params:
            arguments["params"] = params
        return self._call_tool("step", arguments)

    def evaluate(
        self,
        instance_id: str,
        messages: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """
        Sends a request to evaluate the specified environment instance and returns the evaluation result.

        Args:
            instance_id: The ID of the environment instance to be evaluated.
            messages: A dictionary containing messages for the evaluation.
            params: A dictionary containing additional parameters for the evaluation.

        Returns:
            The evaluation result.
        """
        arguments: Dict[str, Any] = {"instance_id": instance_id}
        if messages:
            arguments["messages"] = messages
        if params:
            arguments["params"] = params
        return self._call_tool("evaluate", arguments)

    def release_instance(self, instance_id: str) -> bool:
        """
        Sends a request to release the specified environment instance.

        Args:
            instance_id: The ID of the environment instance to be released.

        Returns:
            True if the release operation was successful.
        """
        return self._call_tool("release_instance", {"instance_id": instance_id})


def main():
    """
    Demonstrates the use of EnvClient by performing a sequence of operations:
    - Creating an environment with an envservice component
    - Fetching available tasks for a given environment type
    - Creating an instance based on one of the fetched tasks
    - Stepping through the created instance with a specified action
    - Evaluating the instance
    - Releasing the instance
    - Destroying the environment

    This function is intended to be run as a standalone script to test the functionality of the EnvClient.
    """
    client = EnvClient()

    # Create environment with envservice component
    env_id = client.create_env(component_name="benchmark_appworld")
    print(f"Created environment: {env_id}")

    try:
        env_type = "appworld"
        # get the task list
        task_ids = client.get_env_profile(env_type)
        print(f"Available tasks: {task_ids}")

        # init instance
        task_id = task_ids[0]
        init_response = client.create_instance(env_type, task_id)
        print("init state", init_response)
        instance_id = init_response["info"]["instance_id"]
        query = init_response["state"]
        print(f"Created instance {instance_id} with query: {query}")

        # act
        action = {"role": "assistant", "content": "print('hello appworld!!')"}
        result = client.step(instance_id, action)
        print(f"Step result: {result}")

        # evaluate
        score = client.evaluate(instance_id)
        print(f"Evaluation score: {score}")

        # release instance
        success = client.release_instance(instance_id)
        print(f"Instance released: {success}")
    finally:
        # destroy environment
        destroyed = client.destroy_env()
        print(f"Environment destroyed: {destroyed}")


if __name__ == "__main__":
    main()
