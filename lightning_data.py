from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from pytorch_lightning import LightningDataModule
import warnings
from pathlib import Path
import torch

warnings.filterwarnings("ignore", ".*does not have many workers.*")

class PromptDataModule(LightningDataModule):
    """LightningDataModule for loading pre-computed prompt tensors."""
    def __init__(
        self,
        data_path,
        train_size=0.95,
        limit_prompts=None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.data_dir = None
        self.files = None
        self.train_data = None
        self.val_data = None

    def setup(self, stage):
        self.data_dir = Path(self.hparams.data_path)
        self.files = list(self.data_dir.glob('*.pt'))

        prompts = self.files
        if self.hparams.limit_prompts is not None:
            prompts = prompts[: self.hparams.limit_prompts]
        num_train = int(len(prompts) * self.hparams.train_size)
        self.train_data = PromptDataset(prompts[:num_train])
        self.val_data = PromptDataset(prompts[num_train:])

    def train_dataloader(self):
        return DataLoader(self.train_data, shuffle=True, batch_size=None, num_workers=0)

    def val_dataloader(self):
        return DataLoader(self.val_data, batch_size=None, num_workers=0)


class PromptDataset(Dataset):
    """Dataset that loads pre-computed prompt tensors from .pt files."""

    def __init__(self, prompts) -> None:
        super().__init__()
        self.prompts = prompts

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, index):
        prompt = torch.load(self.prompts[index])
        return prompt
