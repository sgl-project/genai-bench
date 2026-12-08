from genai_bench.logging import init_logger
from genai_bench.metrics.metrics import RequestLevelMetrics
from genai_bench.protocol import (
    UserChatResponse,
    UserImageGenerationResponse,
    UserResponse,
    UserTextToSpeechResponse,
)

logger = init_logger(__name__)


class RequestMetricsCollector:
    """
    A class to collect and calculate metrics for individual requests.

    Attributes:
        metrics (RequestLevelMetrics): An instance to store metrics related
            to a single request.
    """

    def __init__(self):
        self.metrics = RequestLevelMetrics()

    def calculate_metrics(
        self,
        response: UserResponse,
    ):
        """
        Calculates various metrics from the response of a request.

        Args:
            response (UserResponse): The customized UserResponse object
                containing the response data needed to calculate metrics.
        """
        assert response.num_prefill_tokens is not None, (
            "response.num_prefill_tokens is None"
        )
        assert response.time_at_first_token is not None, (
            "response.time_at_first_token is None"
        )
        assert response.start_time is not None, "response.start_time is None"
        assert response.end_time is not None, "response.end_time is None"

        # Safely calculate common metrics
        self.metrics.num_input_tokens = response.num_prefill_tokens
        self.metrics.ttft = response.time_at_first_token - response.start_time
        self.metrics.e2e_latency = response.end_time - response.start_time
        self.metrics.total_tokens = self.metrics.num_input_tokens

        # Calculate prefill throughput
        self.metrics.input_throughput = (
            self.metrics.num_input_tokens / self.metrics.ttft
            if self.metrics.ttft
            else 0
        )

        # Check if the response is a UserChatResponse for output metrics
        if isinstance(response, UserChatResponse):
            self._calculate_output_metrics(response)
        elif isinstance(response, UserTextToSpeechResponse):
            self._reset_output_metrics()
            output_latency = self.metrics.e2e_latency - self.metrics.ttft
            if output_latency > 0 and response.audio_bytes > 0:
                self.metrics.audio_throughput = response.audio_bytes / output_latency
        elif isinstance(response, UserImageGenerationResponse):
            # For image generation (non-streaming), use same approach as embeddings
            # to avoid filter_metrics setting tpot/output_inference_speed to None
            self._reset_output_metrics()
        else:
            # For non-chat responses, reset output metrics to avoid NoneType
            # Error in AggregatedMetricsCollector
            self._reset_output_metrics()

    def _calculate_output_metrics(self, response: UserChatResponse):
        """
        Helper function to calculate output metrics from a UserChatResponse.
        """
        assert response.tokens_received is not None, "response.tokens_received is None"
        self.metrics.num_output_tokens = response.tokens_received
        self.metrics.num_reasoning_tokens = response.reasoning_tokens or 0
        self.metrics.total_tokens += self.metrics.num_output_tokens
        self.metrics.output_latency = self.metrics.e2e_latency - self.metrics.ttft

        # Avoid divide by zero for tokens
        if self.metrics.num_output_tokens > 1:
            self.metrics.tpot = self.metrics.output_latency / (
                self.metrics.num_output_tokens - 1
            )
            # output_latency is 0 when every token arrived with the end of the
            # response, e.g. a non-streaming response or a stream whose first
            # token was never seen, so no decode interval was measured. Report 0
            # like output_throughput below instead of dividing by zero.
            self.metrics.output_inference_speed = (
                1 / self.metrics.tpot if self.metrics.tpot else 0
            )
            self.metrics.output_throughput = (
                (self.metrics.num_output_tokens - 1) / self.metrics.output_latency
                if self.metrics.output_latency
                else 0
            )
        else:
            logger.warning(
                f"‼️ num_output_tokens:"
                f"{self.metrics.num_output_tokens} is <= 1. Please check"
                f" your server and request!"
            )

    def _reset_output_metrics(self):
        """Helper function to reset all output-related metrics to 0."""
        for field in RequestLevelMetrics.OUTPUT_METRICS_FIELDS:
            setattr(self.metrics, field, 0)
