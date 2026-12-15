# use myenv-opensim enviro
from dotenv import load_dotenv
load_dotenv()

import argparse
from cli.train import TrainCommand
from cli.visualize_labels import VisualizeLabelsCommand
from cli.create_splits import CreateSplitsCommand
from cli.analyze import AnalyzeCommand
from cli.precompute_features import PrecomputeFeaturesCommand
from cli.make_curves import MakeCurvesCommand
from cli.eval_osim import EvalOpenSimCommand
import nimblephysics as nimble
import logging

def main():
    commands = [TrainCommand(),
                VisualizeLabelsCommand(),
                CreateSplitsCommand(),
                AnalyzeCommand(),
                PrecomputeFeaturesCommand(),
                MakeCurvesCommand(),
                EvalOpenSimCommand()]

    # Create an ArgumentParser object
    parser = argparse.ArgumentParser(
        description='InferBiomechanics Command Line Interface')

    # Split up by command
    subparsers = parser.add_subparsers(dest="command")

    # Add a parser for each command
    for command in commands:
        command.register_subcommand(subparsers)

    # Parse the arguments
    args = parser.parse_args()

    if args.command == 'train':
        import torch.multiprocessing as mp
        mp.set_start_method('spawn', force=True)  # 'spawn' or 'fork' or 'forkserver'

    for command in commands:
        if command.run(args):
            return


if __name__ == '__main__':
    logpath = "log"
    # Create and configure logger
    logging.basicConfig(filename=logpath,
                        format='%(asctime)s %(message)s',
                        filemode='a')

    # Creating an object
    logger = logging.getLogger()
    logger.addHandler(logging.StreamHandler())
    # Setting the threshold of logger to INFO
    logger.setLevel(logging.INFO)
    main()