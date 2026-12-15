import argparse
import os
import torch
from models.FeedForwardRegAndClass import FeedForwardRegAndClass
from models.LSTMRegAndClass import LSTMRegAndClass
from models.TCNRegAndClass import TCNRegAndClass
from models.GNNRegAndClass import GNNRegAndClass
from models.Groundlink import Groundlink
from typing import List, Dict, Tuple
import logging
import opensim as osim
import nimblephysics as nimble
from numpy import ndarray
import numpy as np
import json
from datetime import datetime

class AbstractCommand:
    """
    All of our different activities inherit from this class. This class defines the interface for a CLI command, so
    that it's convenient to split commands across files. It also carries shared logic for loading / saving models, etc.
    """
    def register_subcommand(self, subparsers: argparse._SubParsersAction):
        pass

    def run(self, args: argparse.Namespace) -> bool:
        pass

    def register_model_options(self, parser: argparse.ArgumentParser):
        pass

    def ensure_geometry(self, geometry: str) -> str:
        if geometry is None:
            # Check if the "./Geometry" folder exists, and if not, download it
            if not os.path.exists('./Geometry'):
                print('Downloading the Geometry folder from https://addbiomechanics.org/resources/Geometry.zip')
                exit_code = os.system('wget https://addbiomechanics.org/resources/Geometry.zip')
                if exit_code != 0:
                    print('ERROR: Failed to download Geometry.zip. You may need to install wget. If you are on a Mac, '
                          'try running "brew install wget"')
                    return False
                os.system('unzip ./Geometry.zip')
                os.system('rm ./Geometry.zip')
            geometry = './Geometry'
        print('Using Geometry folder: ' + geometry)
        geometry = os.path.abspath(geometry)
        if not geometry.endswith('/'):
            geometry += '/'
        return geometry
    
    def get_model(self,
                  num_dofs: int,
                  num_joints: int,
                  model_type: str = 'feedforward-reg-and-class',
                  history_len: int = 5,
                  stride: int = 1,
                  hidden_dims: List[int] = [512],
                  std_output_size: int = 128,
                  activation: str = 'relu',
                  batchnorm: bool = False,
                  layernorm: bool = False,
                  dropout_prob: float = 0.0,
                  root_history_len: int = 5,
                  output_data_format: str = 'all_frames',
                  device: str = 'cpu',
                  filter_cop: bool = False,
                  constrain_cop: bool = True,
                  cop_frame: str = 'ref_frame',
                  output_history_as_inputs: bool = False,
                  com_physics_as_inputs: bool = False,
                  wbam_as_inputs: bool = False,
                  zmp_as_inputs: bool = False,
                  root_history_as_inputs: bool = False,
                  tau_as_outputs: bool = False,
                  predict_contact: bool = True,
                  node_type: str = 'mlp',
                  total_loads_node_type: str = 'mlp',
                  use_intermed_supervision: bool = False,
                  autoreg_history_len: int = 10,
                  seed: int = 42,
                  gnn_adaptive: bool = False,
                  ik_dofs_to_remove: List[str] = ["pelvis_"],
                  ik_types_to_use: List[str] = ["pos"],
                  gnn_add_lstm: bool = False):
        if model_type == 'feedforward-reg-and-class':
            model = FeedForwardRegAndClass(
                num_dofs,
                num_joints,
                history_len,
                output_data_format,
                activation,
                stride=stride,
                hidden_dims=hidden_dims,
                batchnorm=batchnorm,
                dropout_prob=dropout_prob,
                root_history_len=root_history_len,
                device=device,
                filter_cop=filter_cop,
                constrain_cop=constrain_cop,
                cop_frame=cop_frame,
                output_history_as_inputs=output_history_as_inputs,
                com_physics_as_inputs=com_physics_as_inputs,
                wbam_as_inputs=wbam_as_inputs,
                zmp_as_inputs=zmp_as_inputs,
                tau_as_outputs=tau_as_outputs,
                predict_contact=predict_contact,
                ik_dofs_to_remove=ik_dofs_to_remove,
                ik_types_to_use=ik_types_to_use
            )
        elif model_type == 'groundlink':
            model = Groundlink(
                num_dofs=num_dofs,
                num_joints=num_joints,
                root_history_len=root_history_len,
                output_data_format=output_data_format,
                device=device,
                com_physics_as_inputs=com_physics_as_inputs,
                wbam_as_inputs=wbam_as_inputs,
                zmp_as_inputs=zmp_as_inputs,
                cop_frame=cop_frame,
                ik_dofs_to_remove=ik_dofs_to_remove,
                ik_types_to_use=ik_types_to_use
            )
        elif model_type == 'lstm':
            model = LSTMRegAndClass(
                num_dofs,
                num_joints,
                history_len,
                output_data_format,
                activation,
                stride=stride,
                hidden_size=hidden_dims[0],
                num_layers=len(hidden_dims),
                batchnorm=batchnorm,
                dropout_prob=dropout_prob,
                root_history_len=root_history_len,
                device=device,
                filter_cop=filter_cop,
                constrain_cop=constrain_cop,
                cop_frame=cop_frame,
                output_history_as_inputs=output_history_as_inputs,
                com_physics_as_inputs=com_physics_as_inputs,
                wbam_as_inputs=wbam_as_inputs,
                zmp_as_inputs=zmp_as_inputs,
                tau_as_outputs=tau_as_outputs,
                predict_contact=predict_contact,
                ik_dofs_to_remove=ik_dofs_to_remove,
                ik_types_to_use=ik_types_to_use
            )
        elif model_type == 'tcn':
            model = TCNRegAndClass(
                num_dofs,
                num_joints,
                history_len,
                output_data_format,
                activation,
                stride=stride,
                hidden_size=hidden_dims,
                num_layers=len(hidden_dims),
                batchnorm=batchnorm,
                dropout_prob=dropout_prob,
                root_history_len=root_history_len,
                device=device,
                filter_cop=filter_cop,
                constrain_cop=constrain_cop,
                cop_frame=cop_frame,
                output_history_as_inputs=output_history_as_inputs,
                com_physics_as_inputs=com_physics_as_inputs,
                wbam_as_inputs=wbam_as_inputs,
                zmp_as_inputs=zmp_as_inputs,
                tau_as_outputs=tau_as_outputs,
                predict_contact=predict_contact,
                ik_dofs_to_remove=ik_dofs_to_remove,
                ik_types_to_use=ik_types_to_use
            )
        elif model_type == 'gnn':
            model = GNNRegAndClass(
                hidden_dims=hidden_dims,
                output_data_format=output_data_format,
                device=device,
                dropout_prob=dropout_prob,
                std_input_size=std_output_size,
                gnn_adaptive=gnn_adaptive,
                com_physics_as_inputs=com_physics_as_inputs,
                wbam_as_inputs=wbam_as_inputs,
                zmp_as_inputs=zmp_as_inputs,
                constrain_cop=constrain_cop,
                cop_frame=cop_frame,
                predict_contact=predict_contact,
                ik_dofs_to_remove=ik_dofs_to_remove,
                ik_types_to_use=ik_types_to_use,
                use_intermed_supervision=use_intermed_supervision,
                gnn_add_lstm=gnn_add_lstm
            )

        else:
            raise ValueError(f"Unsupported model type {model_type}.")

        return model

    def load_latest_checkpoint(self, model, device, optimizer=None, checkpoint_dir="../checkpoints", is_training=False) -> Tuple[int, int, float, int]:
        if not os.path.exists(checkpoint_dir):
            if is_training:
                print(f"Checkpoint directory ({checkpoint_dir}) does not exist! Starting training from scratch.")
                return None, None, None, 0  # order: epoch, batch, best_score, earlystop_counter
            else:  # we need a valid checkpoint for eval
                raise FileNotFoundError(f"Checkpoint directory ({checkpoint_dir}) does not exist! Cannot eval model.")

        # Get all the checkpoint files
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt") and not f.startswith(".")]

        # If there are no checkpoints, return
        if not checkpoints:
            print("No checkpoints available!")
            return None, None, None, 0  # order: epoch, batch, best_score, earlystop_counter

        # Sort the files based on the epoch and batch numbers in their filenames
        if any("epoch" in checkpoint_file for checkpoint_file in checkpoints):
            checkpoints.sort(key=lambda x: (int(x.split('_')[1]), int(x.split('_')[3].split('.')[0])))
        else:  # use early stopping one
            assert checkpoints[0] == "earlystop_checkpoint.pt"

        # Get the path of the latest checkpoint
        latest_checkpoint = os.path.join(checkpoint_dir, checkpoints[-1])

        logging.info(f"{latest_checkpoint=}")
        # Load the checkpoint
        if device == 'cpu':
            checkpoint = torch.load(latest_checkpoint, map_location=torch.device('cpu'))
        else:
            checkpoint = torch.load(latest_checkpoint)

        # Load the model and optimizer states
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # You might also want to return the epoch, batch number, and early stopping info so you can continue training from there
        epoch = checkpoint['epoch']
        
        if checkpoints[0] == "earlystop_checkpoint.pt":  # early stopping; currently implementing not saving batch with earlystop checkpoint
            batch = checkpoint['batch'] if 'batch' in checkpoint else None
        else:  # grab from checkpoint name
            batch = checkpoints[-1].split('_')[3].split('.')[0]
        if batch is not None: batch = int(batch)
        
        best_score = float(checkpoint['best_score']) if 'best_score' in checkpoint else None
        earlystop_counter = int(checkpoint['earlystop_counter']) if 'earlystop_counter' in checkpoint else 0

        print(f"Loaded checkpoint from epoch {epoch}, batch {batch}, with earlystop_counter = {earlystop_counter} and best_score = {best_score}")

        return epoch, batch, best_score, earlystop_counter
    

    # OpenSim helper functions:
    def set_state_osim_to_vel(self,
                        state_osim: osim.simbody.State, 
                        framepass: nimble.biomechanics.FramePass,
                        osim_coordinate_map: Dict[int, int]):
        pos = framepass.pos
        vel = framepass.vel
        for k, v in osim_coordinate_map.items():
            state_osim.updQ()[k] = pos[v]
            state_osim.updU()[k] = vel[v]

    def set_state_osim_to_acc(self,
                    osimNumCoordinates: int,
                    osim_coordinate_map: dict,
                    state_osim: osim.simbody.State, 
                    pos_nimble: ndarray,
                    vel_nimble: ndarray,
                    acc_nimble: ndarray):
        
        udot = osim.Vector(osimNumCoordinates, 0.0)
        assert pos_nimble.ndim == vel_nimble.ndim == acc_nimble.ndim == 1
        for k, v in osim_coordinate_map.items():
            state_osim.updQ()[k] = float(pos_nimble[v])
            state_osim.updU()[k] = float(vel_nimble[v])
            udot[k] = float(acc_nimble[v])

        return udot

    def map_nimble_to_opensim(self, osim_model: osim.Model, nimb_model: nimble.dynamics.Skeleton) -> Dict[int, int]:
        """
        Parameters:
        subject_osim (osim.Model): The OpenSim model.
        skeleton (nimble.dynamics.Skeleton): The Nimble skeleton.

        Returns:
        Dict[int, int]: A dictionary mapping OpenSim coordinate indices to Nimble DOF indices.
        """

        osimNumCoordinates: int = osim_model.getNumCoordinates()
        stateVariableNames: List[str] = osim.createStateVariableNamesInSystemOrder(osim_model)
        osimCoordinateNames: List[str] = [stateVariableNames[ic].replace("/value", "") for ic in range(osimNumCoordinates)]
        dof_names: List[str] = [dof.getName() for dof in nimb_model.getDofs()]
        
        # Create a mapping from OpenSim coordinates to Nimble DOFs
        osim_coordinate_map: Dict[int, int] = {}
        for icoord, coordinateName in enumerate(osimCoordinateNames):
            for idof, dof_name in enumerate(dof_names):
                if dof_name in coordinateName:
                    osim_coordinate_map[icoord] = idof
                    break

        return osim_coordinate_map
    
   # For error reporting:
    def calc_err_1d(self, true, pred, method = "rmse"):
        assert true.shape == pred.shape
        assert true.ndim == pred.ndim == 1  # just time/frames dim
        
        valid_timestamps_mask = np.isfinite(true) & np.isfinite(pred)
        if not np.any(valid_timestamps_mask): return np.nan
        diff = true[valid_timestamps_mask] - pred[valid_timestamps_mask]
        if method == "rmse":
            err = np.sqrt(np.mean((diff)**2))
        elif method == "mae":
            err = np.mean(np.abs(diff))
        else:
            raise ValueError(f"Invalid error method type: {method}")
        return err

    # For saving settings
    def save_args_to_file(self, args: argparse.Namespace, outdir: str, filename: str = None):
        os.makedirs(outdir, exist_ok=True)

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{getattr(args, 'command', 'args')}_{timestamp}.json"

        filepath = os.path.join(outdir, filename)

        with open(filepath, "w") as f:
            json.dump(vars(args), f, indent=4)

        print(f"Saved command-line arguments to: {filepath}")
