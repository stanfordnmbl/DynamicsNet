import torch
import torch.nn as nn
from typing import List
from data.AddBiomechanicsDataset import InputDataKeys, OutputDataKeys, SkeletonNames
import logging
from functorch import combine_state_for_ensemble, vmap

class Transpose(nn.Module):
	def __init__(self, dim1, dim2):
		super().__init__()
		self._dim1, self._dim2 = dim1, dim2

	def extra_repr(self):
		return "{}, {}".format(self._dim1, self._dim2)

	def forward(self, input):
		return input.transpose(self._dim1, self._dim2)

class Groundlink(nn.Module):
	def __init__(self, 
			  num_dofs: int, 
			  num_joints: int, 
			  root_history_len:int, 
			  output_data_format: str, 
			  cnn_kernel=7, 
			  cnn_dropout=0.0,
			  fc_depth = 4,  # using bigger depth to account for more output feats
			  fc_dropout=0.2,
			  device: str = 'cpu',
			  com_physics_as_inputs: bool = False,
			  wbam_as_inputs: bool = False,
			  zmp_as_inputs: bool = False,
			  cop_frame: str = 'ref_frame',
			  ik_dofs_to_remove: List[str] = ["pelvis_"],
              ik_types_to_use: List[str] = ["pos"]):
		super().__init__()
		self.num_dofs = num_dofs
		self.num_joints = num_joints
		self.root_history_len = root_history_len
		self.output_data_format = output_data_format
		self.device = device
		self.com_physics_as_inputs = com_physics_as_inputs
		self.wbam_as_inputs = wbam_as_inputs
		self.zmp_as_inputs = zmp_as_inputs
		self.cop_frame = cop_frame
		self.ik_dofs_to_remove = ik_dofs_to_remove
		self.ik_types_to_use = ik_types_to_use

		# Remove some DoFs from IK features
		self.keep_dof_indices = torch.tensor(
							[i for i, dof in enumerate(SkeletonNames.DOF_NAMES)
							if not any(dof_substr in dof for dof_substr in ik_dofs_to_remove)],
							device=self.device
							)
		print(f"{self.keep_dof_indices=}")
		
		# Get dim sizes
		base_input_size = (len(self.keep_dof_indices)) * len(self.ik_types_to_use) + 12 + num_joints * 3 + (6*4)
		com_physics_size = 6 if self.com_physics_as_inputs else 0
		wbam_size = 3 if self.wbam_as_inputs else 0
		zmp_size = 9 if self.zmp_as_inputs else 0
		input_size = (base_input_size + com_physics_size + wbam_size + zmp_size)
		cnn_features = [input_size, 128, 128, 256, 256]
		features_out = 24

		def get_layers():
			## Preprocess part
			pre_layers = [																# N x F x J x [...]
				torch.nn.Flatten(start_dim=2, end_dim=-1),								# N x F x C
				Transpose(-2, -1),														# N x C x F
			]		
			
			## Convolutional part
			conv = lambda c_in, c_out: torch.nn.Conv1d(c_in, c_out, cnn_kernel, padding=cnn_kernel//2, padding_mode="replicate", device=self.device)
			cnn_layers = []
			for c_in, c_out in zip(cnn_features[:-1], cnn_features[1:]):				# N x C x F
				cnn_layers += [
					torch.nn.Dropout(p=cnn_dropout),									# N x Ci x F
					conv(c_in, c_out),													# N x Ci x F
					torch.nn.ELU(),														# N x Ci x F
				]
			
			## Fully connected part
			fc_layers = [Transpose(-2, -1)]												# N x F x Cn
			for _ in range(fc_depth - 1):
				fc_layers += [															# N x F x Ci
					torch.nn.Dropout(p=fc_dropout),										# N x F x Ci
					torch.nn.Linear(cnn_features[-1], cnn_features[-1], device=self.device),				# N x F x Ci
					torch.nn.ELU()														# N x F x Ci
				]
			fc_layers += [																# N x F x Ci
				torch.nn.Dropout(p=fc_dropout),											# N x F x 2*Co
				torch.nn.Linear(cnn_features[-1], features_out, bias=False, device=self.device),						# N x F x 2*Co
				# torch.nn.Softplus(),													# N x F x 2*Co
			]
			return pre_layers, cnn_layers, fc_layers
		
		pre, cnn, fc = get_layers()
		self.pre_net = self.initialize(nn.Sequential(*pre))
		self.cnn = self.initialize(nn.Sequential(*cnn))
		self.fc = self.initialize(nn.Sequential(*fc))
		logging.info(f"{self.pre_net=}, {self.cnn=}, {self.fc=}")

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


	def initialize(self, net):
		GAINS = {
			torch.nn.Sigmoid:	torch.nn.init.calculate_gain("sigmoid"),
			torch.nn.ReLU:		torch.nn.init.calculate_gain("relu"),
			torch.nn.LeakyReLU:	torch.nn.init.calculate_gain("leaky_relu"),
			torch.nn.ELU:		torch.nn.init.calculate_gain("relu"),
			torch.nn.Softplus:	torch.nn.init.calculate_gain("relu"),
		}
		for layer, activation in zip(list(net)[:-1], list(net)[1:]):
			if len(list(layer.parameters())) > 0 and type(activation) in GAINS:
				if not isinstance(activation, type):
					activation = type(activation)
				if activation not in GAINS:
					raise Exception("Initialization not defined for activation '{}'.".format(type(activation)))
				if isinstance(layer, torch.nn.Linear):
					torch.nn.init.xavier_normal_(layer.weight, GAINS[activation])
					if layer.bias is not None:
						torch.nn.init.zeros_(layer.bias)
				elif isinstance(layer, torch.nn.Conv1d):
					torch.nn.init.xavier_normal_(layer.weight, GAINS[activation])
					if layer.bias is not None:
						torch.nn.init.zeros_(layer.bias)
				else:
					raise Exception("Initialization not defined for layer '{}'.".format(type(layer)))
		return net


	def forward(self, input):
		# 1. Concatenate inputs, and flatten them to be a single long vector for each batch entry. That means each
		# timestep in the input data gets concatenated end-to-end.
		inputs_list = []
		for key in self.inputs_keys:
			if key in [InputDataKeys.POS, InputDataKeys.VEL, InputDataKeys.ACC]:
				inputs_list.append(input[key][:, :, self.keep_dof_indices])
			else:
				inputs_list.append(input[key])

		inputs = torch.concat(inputs_list, dim=-1)
		
		# 2. Run forward pass
		x = self.pre_net(inputs)
		x = self.cnn(x)
		if self.output_data_format == 'all_frames':
			x = self.fc(x)
		else:
			x = self.fc(x[:, :, -1:])
		
		# 3. Break the output back up into separate tensors for each output variable. Predicts just a single frame of
		# output, given the input context.
		if self.cop_frame == 'body':
			cop_key = OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME
		elif self.cop_frame == 'ref_frame':
			cop_key = OutputDataKeys.GROUND_CONTACT_COPS
		return {
			cop_key: x[:, :, 0:6].contiguous(),
			OutputDataKeys.GROUND_CONTACT_FORCES: x[:, :, 6:12].contiguous(),
			OutputDataKeys.GROUND_CONTACT_TORQUES: x[:, :, 12:18].contiguous(),
			OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT: x[:, :, 18:24].contiguous()
		}
