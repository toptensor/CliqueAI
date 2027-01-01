import copy
import time
from abc import ABC, abstractmethod

import bittensor as bt
from common.utils.config import add_args, check_config, config


class BaseNeuron(ABC):
    """
    Base class for Bittensor miners. This class is abstract and should be inherited by a subclass. It contains the core logic for all neurons; validators and miners.

    In addition to creating a wallet, subtensor, and metagraph, this class also handles the synchronization of the network state via a basic checkpointing mechanism based on epoch length.
    """

    neuron_type: str = "BaseNeuron"
    REGISTRATION_CHECK_ATTEMPTS: int = 3
    REGISTRATION_CHECK_RETRY_SECONDS: float = 12.0

    @classmethod
    def check_config(cls, config: "bt.Config"):
        check_config(cls, config)

    @classmethod
    def add_args(cls, parser):
        add_args(cls, parser)

    @classmethod
    def config(cls):
        return config(cls)

    subtensor: "bt.Subtensor"
    wallet: "bt.Wallet"
    metagraph: "bt.Metagraph"

    @property
    def block(self):
        block_cache_ttl = self.config.neuron.block_cache_ttl
        if block_cache_ttl <= 0:
            return self.subtensor.get_current_block()

        now = time.time()
        if (
            not hasattr(self, "_cached_block")
            or now - self._cached_block_time >= block_cache_ttl
        ):
            self._cached_block = self.subtensor.get_current_block()
            self._cached_block_time = now
        return self._cached_block

    def __init__(self, config=None):
        self.config = copy.deepcopy(config) if config is not None else self.config()
        self.check_config(self.config)
        
        # Set up logging with the provided configuration.
        bt.logging.set_config(config=self.config.logging)

        # If a gpu is required, set the device to cuda:N (e.g. cuda:0)
        self.device = self.config.neuron.device

        # Log the configuration for reference.
        bt.logging.info(self.config)

        # Build Bittensor objects
        # These are core Bittensor classes to interact with the network.
        bt.logging.info("Setting up bittensor objects.")

        self.wallet = bt.Wallet(config=self.config)
        self.subtensor = self._connect_subtensor()
        self.metagraph = self.subtensor.metagraph(self.config.netuid)

        bt.logging.info(f"Wallet: {self.wallet}")
        bt.logging.info(f"Subtensor: {self.subtensor}")
        bt.logging.info(f"Metagraph: {self.metagraph}")

        # Check if the miner is registered on the Bittensor network before proceeding further.
        self.check_registered()

        # Each miner gets a unique identity (UID) in the network for differentiation.
        self.uid = self.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)
        bt.logging.info(
            f"Running neuron on subnet: {self.config.netuid} with uid {self.uid} using network: {self.subtensor.chain_endpoint}"
        )
        self.highest_block = 0
        self.block_advanced_at = time.monotonic()
        self.last_set_weight = 0
        self.step = 0
        self.init_step = 0

    @abstractmethod
    async def forward(self, synapse: bt.Synapse) -> bt.Synapse: ...

    @abstractmethod
    def run(self): ...

    def sync(self):
        """
        Wrapper for synchronizing the state of the network for the given miner or validator.
        """
        self.reconnect_if_chain_stalled()

        # Ensure miner or validator hotkey is still registered on the network.
        self.check_registered()

        if self.should_sync_metagraph():
            self.resync_metagraph()

        if self.should_set_weights():
            self.set_weights()

        # Always save state.
        self.save_state()

    def _connect_subtensor(self) -> "bt.Subtensor":
        return bt.Subtensor(network=self.config.subtensor.network, config=self.config)

    def reconnect_if_chain_stalled(self):
        """
        Reconnect when the block stops advancing: a stalled RPC node raises no error.
        """
        timeout = self.config.neuron.block_stall_timeout
        if timeout <= 0:
            return

        block = self.block
        now = time.monotonic()
        if block > self.highest_block:
            self.highest_block = block
            self.block_advanced_at = now
            return

        stalled_seconds = now - self.block_advanced_at
        if stalled_seconds < timeout:
            return

        bt.logging.warning(
            f"Block has not advanced past {self.highest_block} for "
            f"{stalled_seconds:.0f} seconds. Reconnecting to the chain."
        )
        try:
            subtensor = self._connect_subtensor()
        except Exception as e:
            bt.logging.error(f"Failed to reconnect to the chain: {e}")
            return

        stale_subtensor, self.subtensor = self.subtensor, subtensor
        self.block_advanced_at = now
        self.__dict__.pop("_cached_block", None)
        try:
            stale_subtensor.close()
        except Exception as e:
            bt.logging.warning(f"Failed to close the stale chain connection: {e}")

    def check_registered(self):
        # --- Check for registration.
        # A single query can wrongly report a registered hotkey as missing.
        for attempt in range(1, self.REGISTRATION_CHECK_ATTEMPTS + 1):
            if self.subtensor.is_hotkey_registered(
                netuid=self.config.netuid,
                hotkey_ss58=self.wallet.hotkey.ss58_address,
            ):
                return
            if attempt < self.REGISTRATION_CHECK_ATTEMPTS:
                bt.logging.warning(
                    f"Hotkey {self.wallet.hotkey.ss58_address} not found on netuid "
                    f"{self.config.netuid} (attempt {attempt}/"
                    f"{self.REGISTRATION_CHECK_ATTEMPTS}), retrying in "
                    f"{self.REGISTRATION_CHECK_RETRY_SECONDS}s."
                )
                time.sleep(self.REGISTRATION_CHECK_RETRY_SECONDS)

        bt.logging.error(
            f"Wallet: {self.wallet} is not registered on netuid {self.config.netuid}."
            f" Please register the hotkey using `btcli subnets register` before trying again"
        )
        exit()

    def should_sync_metagraph(self):
        """
        Check if enough epoch blocks have elapsed since the last checkpoint to sync.
        """
        if self.metagraph.block is None:
            return True

        # Check if enough time has passed since the last sync.
        if self.block - self.metagraph.block < (self.config.neuron.epoch_length / 2):
            return False

        # Ensure it's past the midpoint of the current epoch.
        subnet_info = self.subtensor.get_subnet_info(
            netuid=self.config.netuid, block=self.block
        )
        if subnet_info.blocks_since_epoch * 2 < self.config.neuron.epoch_length:
            return False
        return True

    def should_set_weights(self) -> bool:
        if self.config.neuron.disable_set_weights:
            return False

        # Don't set weights if you're a miner.
        if self.neuron_type == "MinerNeuron":
            return False

        # Don't set weights on initialization.
        if self.step == 0:
            return False

        # Don't set weights until enough startup steps have passed.
        if (
            self.step - self.init_step
        ) < self.config.neuron.min_steps_before_set_weights:
            return False

        # Check if enough epoch blocks have elapsed since the last epoch.
        if (self.block - self.last_set_weight) < (self.config.neuron.epoch_length / 2):
            bt.logging.debug(
                f"Not setting weights because only {self.block - self.last_set_weight} blocks have elapsed since the last time weights were set, which is less than half of the configured epoch length of {self.config.neuron.epoch_length} blocks."
            )
            return False

        # Ensure it's past the midpoint of the current epoch.
        subnet_info = self.subtensor.get_subnet_info(
            netuid=self.config.netuid, block=self.block
        )
        if subnet_info.blocks_since_epoch * 2 < self.config.neuron.epoch_length:
            bt.logging.debug(
                f"Not setting weights because we are only {subnet_info.blocks_since_epoch} blocks into the current epoch, which is less than half of the configured epoch length of {self.config.neuron.epoch_length} blocks."
            )
            return False
        return True

    def save_state(self):
        bt.logging.trace(
            "save_state() not implemented for this neuron. You can implement this function to save model checkpoints or other useful data."
        )

    def load_state(self):
        bt.logging.trace(
            "load_state() not implemented for this neuron. You can implement this function to load model checkpoints or other useful data."
        )
