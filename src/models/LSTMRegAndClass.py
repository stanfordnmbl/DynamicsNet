import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from data.AddBiomechanicsDataset import InputDataKeys, OutputDataKeys, SkeletonNames
import logging
#from scipy.signal import butter, filtfilt

ACTIVATION_FUNCS = {
    "relu": nn.ReLU(),
    "tanh": nn.Tanh(),
    "sigmoid": nn.Sigmoid()
}


class LSTMRegAndClass(nn.Module):
    num_dofs: int
    num_joints: int
    history_len: int
    root_history_len: int

    def __init__(self,
                 num_dofs: int,
                 num_joints: int,
                 history_len: int,
                 output_data_format: str,
                 activation: str,
                 stride: int,
                 root_history_len: int,
                 hidden_size: int = 512,
                 num_layers: int = 1,
                 batchnorm: bool = False,
                 dropout: bool = False,
                 dropout_prob: float = 0.0,
                 device: str = 'cpu',
                 filter_cop: bool = False,
                 constrain_cop: bool = True,
                 cop_frame: str = 'ref_frame',
                 output_history_as_inputs: bool = False,
                 com_physics_as_inputs: bool = False,
                 wbam_as_inputs: bool = False,
                 zmp_as_inputs: bool = False,
                 tau_as_outputs: bool = False,
                 predict_contact: bool = True,
                 ik_dofs_to_remove: List[str] = ["pelvis_"],
                 ik_types_to_use: List[str] = ["pos"]):
        super(LSTMRegAndClass, self).__init__()
        self.activation = activation
        self.output_data_format = output_data_format
        self.num_dofs = num_dofs
        self.num_joints = num_joints
        self.history_len = history_len
        self.root_history_len = root_history_len
        self.device = device
        self.filter_cop = filter_cop
        self.constrain_cop = constrain_cop
        self.cop_frame = cop_frame
        self.output_history_as_inputs = output_history_as_inputs
        self.com_physics_as_inputs = com_physics_as_inputs
        self.wbam_as_inputs = wbam_as_inputs
        self.zmp_as_inputs = zmp_as_inputs
        self.tau_as_outputs = tau_as_outputs
        self.predict_contact = predict_contact
        self.ik_dofs_to_remove = ik_dofs_to_remove
        self.ik_types_to_use = ik_types_to_use

        # Remove some DoFs from IK features
        self.keep_dof_indices = torch.tensor(
                            [i for i, dof in enumerate(SkeletonNames.DOF_NAMES)
                            if not any(dof_substr in dof for dof_substr in ik_dofs_to_remove)],
                            device=self.device
                            )
        print(f"{self.keep_dof_indices=}")

        print('num dofs: ' + str(num_dofs) + ', num joints: ' + str(num_joints)+', history len: ' + str(history_len), f"{stride=}")

        # Compute input and output sizes

        # For input, we need each dof, for position and velocity and acceleration, for each frame in the window, and
        # then also the COM acceleration for each frame in the window
        if self.output_history_as_inputs: assert (output_data_format == 'last_frame')
        self.num_output_frames = (history_len // stride) if output_data_format == 'all_frames' else 1
        num_reg_outputs = 24
        if self.tau_as_outputs:
            num_reg_outputs += num_dofs
        self.reg_output_size = num_reg_outputs 
        self.class_output_size = 2 if self.predict_contact else 0 # two contact bodies
        
        base_size = (len(self.keep_dof_indices)) * len(self.ik_types_to_use) + 12 + num_joints * 3 + (6*4)
        output_history_size = self.reg_output_size + self.class_output_size if self.output_history_as_inputs else 0
        com_physics_size = 6 if self.com_physics_as_inputs else 0
        wbam_size = 3 if self.wbam_as_inputs else 0
        zmp_size = 9 if self.zmp_as_inputs else 0

        self.input_size = (base_size + output_history_size + com_physics_size + wbam_size + zmp_size)

        # LSTM module
        if not dropout:
            dropout_prob = 0
        self.lstm = nn.LSTM(input_size=self.input_size,
                                    hidden_size=hidden_size,
                                    num_layers=num_layers,
                                    batch_first=True,
                                    dropout=dropout_prob,
                                    bidirectional=False,
                                    dtype=torch.float32,
                                    device=device)
        logging.info(f"LSTM module: {self.lstm=}")

        # Initialization for regression branch
        self.reg_net = []
        self.reg_net.append(ACTIVATION_FUNCS[self.activation])
        self.reg_net.append(nn.Linear(hidden_size, self.reg_output_size, dtype=torch.float32, device=device))
        self.reg_net = nn.Sequential(*self.reg_net)
        logging.info(f"Regression branch: {self.reg_net=}")

        # Initialization for contact classification branch
        if self.predict_contact:
            self.class_net = []
            self.class_net.append(ACTIVATION_FUNCS[self.activation])
            self.class_net.append(nn.Linear(hidden_size, self.class_output_size, dtype=torch.float32, device=device))
            self.class_net.append(nn.Sigmoid())  # for binary classification
            self.class_net = nn.Sequential(*self.class_net)
            logging.info(f"Classification branch: {self.class_net=}")

        # Gather input keys
        inputs_keys = self.ik_types_to_use + [
            InputDataKeys.ROOT_LINEAR_VEL,
            InputDataKeys.ROOT_ANGULAR_VEL,
            InputDataKeys.ROOT_LINEAR_ACC,
            InputDataKeys.ROOT_ANGULAR_ACC,
            InputDataKeys.JOINT_CENTERS,
            InputDataKeys.HEEL_POS,
            InputDataKeys.HEEL_VEL,
            InputDataKeys.TOES_POS,
            InputDataKeys.TOES_VEL
        ]
        if self.output_history_as_inputs:
            inputs_keys = inputs_keys + [InputDataKeys.OUTPUT_HISTORY_COPS,
                                         InputDataKeys.OUTPUT_HISTORY_FORCES,
                                         InputDataKeys.OUTPUT_HISTORY_TORQUES,
                                         InputDataKeys.OUTPUT_HISTORY_ORIGIN_MOMENTS,
                                         InputDataKeys.OUTPUT_HISTORY_CONTACTS
                                         ]

        if self.com_physics_as_inputs:
            inputs_keys = inputs_keys + [InputDataKeys.COM_ACC_KIN]
            inputs_keys = inputs_keys + [InputDataKeys.COM_POS_KIN]

        if self.wbam_as_inputs:
            inputs_keys = inputs_keys + [InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM]

        if self.zmp_as_inputs:
            inputs_keys = inputs_keys + [InputDataKeys.F_ZMP,
                                       InputDataKeys.M_ZMP,
                                       InputDataKeys.R_ZMP]

        self.inputs_keys = inputs_keys
        print("INPUTS: ")
        print(self.inputs_keys)

    def forward(self, input: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # 1. Concatenate the inputs together and flatten them into a single vector for all timesteps
        #inputs_list = [input[key] for key in self.inputs_keys]
        inputs_list = []
        for key in self.inputs_keys:
            if key in [InputDataKeys.POS, InputDataKeys.VEL, InputDataKeys.ACC]:
                inputs_list.append(input[key][:, :, self.keep_dof_indices])
            else:
                inputs_list.append(input[key])
        #inputs = torch.concat(inputs_list, dim=-1).reshape((input[InputDataKeys.POS].shape[0], -1))
        inputs = torch.concat(inputs_list, dim=-1)

        batch_size = inputs.shape[0]
        # 2. Actually run the forward pass
        lstm_out, _ = self.lstm(inputs)
        x = self.reg_net(lstm_out)
        if self.predict_contact: class_out = self.class_net(lstm_out)

        # Get slice for sequence length dim that corresponds with num output frames
        if self.output_data_format == 'all_frames':
            output_frames_slice = slice(0, self.num_output_frames)
        else:
            output_frames_slice = slice(-1, None)
 
        cops = x[:, output_frames_slice, 0:6].reshape((batch_size, self.num_output_frames, 6))
        if self.constrain_cop:
            # Constrain the CoP to be within a "box" around feet
            cops = torch.tanh(cops)
            scaling_factors = torch.tensor([0.125, 0.05, 0.10, 0.125, 0.05, 0.10], device=self.device).unsqueeze(0).unsqueeze(0)  # x, y, z for both feet; shape = (1, 1, 6)
            cops = cops * scaling_factors
            cops[:, :, 0] += 0.125
            cops[:, :, 3] += 0.125

        # Scale the forces, torques, and origin moments by the contact classification output
        if self.predict_contact: contacts = class_out[:, output_frames_slice, :].reshape((batch_size, self.num_output_frames, 2))
        forces = x[:, output_frames_slice, 6:12].reshape((batch_size, self.num_output_frames, 6))
        torques = x[:, output_frames_slice, 12:18].reshape((batch_size, self.num_output_frames, 6))
        origin_moments = x[:, output_frames_slice, 18:24].reshape((batch_size, self.num_output_frames, 6))
        if self.tau_as_outputs:
            taus = x[:, output_frames_slice, 24:(24+self.num_dofs)].reshape((batch_size, self.num_output_frames, self.num_dofs))

        if self.predict_contact:
            first_foot_scalers = class_out[:, output_frames_slice, 0].reshape((batch_size, self.num_output_frames, 1))
            second_foot_scalers = class_out[:, output_frames_slice, 1].reshape((batch_size, self.num_output_frames, 1))

            forces = forces * torch.cat(
                (
                    # First three elems are X, Y, Z for first contact body
                    first_foot_scalers, first_foot_scalers, first_foot_scalers,
                    # Last three elems are X, Y, Z for second contact body
                    second_foot_scalers, second_foot_scalers, second_foot_scalers
                ), dim=2)

            torques = torques * torch.cat(
                (
                    # First three elems are X, Y, Z for first contact body
                    first_foot_scalers, first_foot_scalers, first_foot_scalers,
                    # Last three elems are X, Y, Z for second contact body
                    second_foot_scalers, second_foot_scalers, second_foot_scalers
                ), dim=2)

            origin_moments = origin_moments * torch.cat(
                (
                    # First six elems are X, Y, Z for first contact body
                    first_foot_scalers, first_foot_scalers, first_foot_scalers,
                    # Last six elems are X, Y, Z for second contact body
                    second_foot_scalers, second_foot_scalers, second_foot_scalers
                ), dim=2)

        if self.output_history_as_inputs:
            # Add the second to last frame of the output history inputs for forces, torques, and origin moments to the outputs
            # to learn an offset
            forces = forces + input[InputDataKeys.OUTPUT_HISTORY_FORCES][:, -2, :].unsqueeze(1)  # shape: batch size, frames, coords
            torques = torques + input[InputDataKeys.OUTPUT_HISTORY_TORQUES][:, -2, :].unsqueeze(1)
            origin_moments = origin_moments + input[InputDataKeys.OUTPUT_HISTORY_ORIGIN_MOMENTS][:, -2, :].unsqueeze(1)

        # 3. Break up the output vector into the different requested components
        if self.cop_frame == 'body':
            cop_key = OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME
        elif self.cop_frame == 'ref_frame':
            cop_key = OutputDataKeys.GROUND_CONTACT_COPS
        output_dict = {
            cop_key: cops.contiguous(),
            OutputDataKeys.GROUND_CONTACT_FORCES: forces.contiguous(),
            OutputDataKeys.GROUND_CONTACT_TORQUES: torques.contiguous(),
            OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT: origin_moments.contiguous()
        }
        if self.predict_contact:
            output_dict[OutputDataKeys.CONTACT] = contacts.contiguous()
        if self.tau_as_outputs:
            output_dict[OutputDataKeys.TAU] = taus.contiguous()
        
        return output_dict
