"""
Base model loading with quantization support.

Supports loading DASD-4B-Thinking or other compatible models with INT4 quantization
for efficient inference while maintaining quality.
"""

import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Union
from pathlib import Path
import logging

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        PreTrainedModel,
        PreTrainedTokenizer,
    )
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    from peft import (
        LoraConfig,
        get_peft_model,
        PeftModel,
        prepare_model_for_kbit_training,
    )
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for base model loading."""

    model_name_or_path: str = "Alibaba-Apsara/DASD-4B-Thinking"

    # Quantization settings
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # Device settings
    device_map: str = "auto"
    max_memory: Optional[Dict[int, str]] = None

    # Model settings
    torch_dtype: str = "auto"
    trust_remote_code: bool = True
    use_cache: bool = True

    # Attention settings
    attn_implementation: str = "sdpa"  # "flash_attention_2", "sdpa", or "eager"

    # Cache directory
    cache_dir: Optional[str] = None

    def __post_init__(self):
        if self.max_memory is None:
            # Default memory allocation for dual GPU setup
            self.max_memory = {
                0: "14GB",  # RTX 5060 Ti - main model
                1: "6GB",   # RTX 4060 - overflow
                "cpu": "48GB",
            }


class BaseModel:
    """
    Wrapper for the base language model with quantization support.

    Handles:
    - Loading quantized models (INT4/INT8)
    - Managing GPU memory across multiple devices
    - Preparing model for LoRA training
    - Efficient inference with KV caching
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        """Initialize the base model wrapper.

        Args:
            config: Model configuration. Uses defaults if not provided.
        """
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers is required. Install with: pip install transformers")

        self.config = config or ModelConfig()
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self._is_loaded = False
        self._device = None

    def load(self) -> "BaseModel":
        """Load the model and tokenizer.

        Returns:
            Self for chaining.
        """
        logger.info(f"Loading model: {self.config.model_name_or_path}")

        # Build quantization config
        quantization_config = self._build_quantization_config()

        # Determine torch dtype
        torch_dtype = self._get_torch_dtype()

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name_or_path,
            trust_remote_code=self.config.trust_remote_code,
            cache_dir=self.config.cache_dir,
        )

        # Ensure pad token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Load model
        model_kwargs = {
            "pretrained_model_name_or_path": self.config.model_name_or_path,
            "quantization_config": quantization_config,
            "device_map": self.config.device_map,
            "max_memory": self.config.max_memory,
            "torch_dtype": torch_dtype,
            "trust_remote_code": self.config.trust_remote_code,
            "use_cache": self.config.use_cache,
            "cache_dir": self.config.cache_dir,
        }

        # Add attention implementation if supported
        if self.config.attn_implementation:
            model_kwargs["attn_implementation"] = self.config.attn_implementation

        try:
            self.model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
        except Exception as e:
            logger.warning(f"Failed to load with {self.config.attn_implementation}: {e}")
            # Fallback without custom attention
            model_kwargs.pop("attn_implementation", None)
            self.model = AutoModelForCausalLM.from_pretrained(**model_kwargs)

        self._is_loaded = True
        self._device = next(self.model.parameters()).device

        # Log memory usage
        self._log_memory_usage()

        return self

    def prepare_for_training(self) -> "BaseModel":
        """Prepare the model for LoRA training.

        This freezes the base model and enables gradient checkpointing.

        Returns:
            Self for chaining.
        """
        if not self._is_loaded:
            raise RuntimeError("Model must be loaded before preparing for training")

        if not HAS_PEFT:
            raise ImportError("peft is required. Install with: pip install peft")

        # Prepare for k-bit training if quantized
        if self.config.load_in_4bit or self.config.load_in_8bit:
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=True,
            )
        else:
            # Just enable gradient checkpointing
            self.model.gradient_checkpointing_enable()

        # Freeze base model parameters
        for param in self.model.parameters():
            param.requires_grad = False

        logger.info("Model prepared for LoRA training")
        return self

    def get_target_modules(self) -> List[str]:
        """Get the target modules for LoRA adaptation.

        Returns:
            List of module names to target.
        """
        # Common target modules for transformer models
        common_targets = [
            "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
            "gate_proj", "up_proj", "down_proj",      # MLP
        ]

        # Verify which modules exist
        available_modules = set()
        for name, _ in self.model.named_modules():
            for target in common_targets:
                if target in name:
                    available_modules.add(target)

        return list(available_modules) if available_modules else common_targets

    def get_num_layers(self) -> int:
        """Get the number of transformer layers.

        Returns:
            Number of layers.
        """
        # Try common attribute names
        for attr in ["num_hidden_layers", "n_layer", "num_layers"]:
            if hasattr(self.model.config, attr):
                return getattr(self.model.config, attr)

        # Count layers manually
        count = 0
        for name, _ in self.model.named_modules():
            if "layers." in name or "h." in name:
                try:
                    layer_idx = int(name.split(".")[1])
                    count = max(count, layer_idx + 1)
                except (ValueError, IndexError):
                    pass

        return count if count > 0 else 32  # Default fallback

    def get_hidden_size(self) -> int:
        """Get the hidden size of the model.

        Returns:
            Hidden dimension size.
        """
        return getattr(self.model.config, "hidden_size", 2048)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Forward pass through the model.

        Args:
            input_ids: Input token IDs.
            attention_mask: Attention mask.
            **kwargs: Additional arguments passed to the model.

        Returns:
            Model outputs.
        """
        if not self._is_loaded:
            raise RuntimeError("Model must be loaded before forward pass")

        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Generate text from the model.

        Args:
            input_ids: Input token IDs.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Top-p sampling parameter.
            do_sample: Whether to use sampling.
            **kwargs: Additional generation arguments.

        Returns:
            Generated token IDs.
        """
        if not self._is_loaded:
            raise RuntimeError("Model must be loaded before generation")

        return self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **kwargs,
        )

    def encode(self, text: Union[str, List[str]], **kwargs) -> torch.Tensor:
        """Encode text to token IDs.

        Args:
            text: Input text or list of texts.
            **kwargs: Additional tokenizer arguments.

        Returns:
            Token IDs tensor.
        """
        return self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            **kwargs,
        ).input_ids.to(self._device)

    def decode(self, token_ids: torch.Tensor, **kwargs) -> Union[str, List[str]]:
        """Decode token IDs to text.

        Args:
            token_ids: Token IDs to decode.
            **kwargs: Additional tokenizer arguments.

        Returns:
            Decoded text.
        """
        return self.tokenizer.batch_decode(
            token_ids,
            skip_special_tokens=True,
            **kwargs,
        )

    def _build_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Build the quantization configuration.

        Returns:
            BitsAndBytesConfig or None if no quantization.
        """
        if not self.config.load_in_4bit and not self.config.load_in_8bit:
            return None

        compute_dtype = getattr(torch, self.config.bnb_4bit_compute_dtype, torch.bfloat16)

        return BitsAndBytesConfig(
            load_in_4bit=self.config.load_in_4bit,
            load_in_8bit=self.config.load_in_8bit,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
        )

    def _get_torch_dtype(self) -> torch.dtype:
        """Get the torch dtype for model loading.

        Returns:
            Torch dtype.
        """
        if self.config.torch_dtype == "auto":
            return "auto"
        return getattr(torch, self.config.torch_dtype, torch.float16)

    def _log_memory_usage(self):
        """Log GPU memory usage after model loading."""
        if not torch.cuda.is_available():
            return

        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1e9
            reserved = torch.cuda.memory_reserved(i) / 1e9
            logger.info(f"GPU {i}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

    @property
    def device(self) -> torch.device:
        """Get the primary device of the model."""
        return self._device

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._is_loaded

    def __repr__(self) -> str:
        status = "loaded" if self._is_loaded else "not loaded"
        return f"BaseModel({self.config.model_name_or_path}, {status})"
