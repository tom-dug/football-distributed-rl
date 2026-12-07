import learner_pb2
import learner_pb2_grpc
from replay_buffer import ThreadSafeReplayBuffer
from threading import Lock
import numpy as np
import threading
from agent import DQNAgent
import time
import grpc
from concurrent import futures
from collections import deque
import torch
from datetime import datetime
import gfootball.env as football_env
import evaluate
import weights_utils
import argparse
import csv
import os



class LearnerService(learner_pb2_grpc.LearnerServiceServicer):
    def __init__(self, buffer: ThreadSafeReplayBuffer, initial_weights: list[learner_pb2.TensorData]):
        super().__init__()
        self.buffer = buffer
        self.version = 0
        self.cached_weights = initial_weights
        self.weights_lock = Lock()
    
    def update_weights(self, new_weights: list[learner_pb2.TensorData]) -> None:
        with self.weights_lock:
            self.cached_weights = new_weights
            self.version += 1
    
    def PushTransitions(self, request, context):
        if len(request.transition) > 0:
            transition = request.transition
            states_, actions_, rewards_, next_states_, dones_ = [], [], [], [], []
            for t in transition:
                states_.append(t.state)
                actions_.append(t.action)
                rewards_.append(t.reward)
                next_states_.append(t.next_state)
                dones_.append(int(t.done))
            states = np.array(states_, np.float32)
            actions = np.array(actions_, np.int64)
            rewards = np.array(rewards_, np.float32)
            next_states = np.array(next_states_, np.float32)
            dones = np.array(dones_, np.float32)
            self.buffer.push_batch(states, actions, rewards, next_states, dones)
            with self.weights_lock:
                version = self.version
            size = len(self.buffer)
            return learner_pb2.PushAck(accepted=True, current_model_version=version, buffer_size=size)
        else:
            with self.weights_lock:
                version = self.version
            return learner_pb2.PushAck(accepted=False, current_model_version=version, buffer_size=len(self.buffer))
            
    def GetWeights(self, request, context):
        with self.weights_lock:
            version = self.version
            weights = self.cached_weights
        if request.current_version >= version:
            return learner_pb2.WeightsResponse(updated=False, model_version=version)
        else:
            return learner_pb2.WeightsResponse(updated=True, model_version=version, tensors=weights)
    
    def get_latest_weights(self):
        with self.weights_lock:
            version = self.version
            weights = self.cached_weights
        return (version, weights)
        


def training_loop(agent:DQNAgent,
                  servicer: LearnerService,
                  buffer: ThreadSafeReplayBuffer,
                  stop_event: threading.Event,
                  batch_size: int = 64,
                  min_buffer_size: int = 1000,
                  publish_frequency: int = 10,
                  target_utd: float = 0.5):
    step = 0
    past_losses = deque(maxlen=20)
    while not stop_event.is_set() and len(buffer) < min_buffer_size:
        time.sleep(0.1)
    start_pushed = buffer.get_total_pushed()
    last_log_time, last_log_step, last_log_pushed = time.monotonic(), 0, start_pushed
    while not stop_event.is_set():
        
        new_transitions = buffer.get_total_pushed() - start_pushed
        while step >= new_transitions * target_utd and not stop_event.is_set():
            time.sleep(0.005)
            new_transitions = buffer.get_total_pushed() - start_pushed
        if stop_event.is_set():
            break
        batch = buffer.sample(batch_size)
        loss = agent.update(batch)
        past_losses.append(loss)
        step += 1
        
        if step % publish_frequency == 0:
            proto = weights_utils.state_dict_to_proto(agent.q_net.state_dict())
            servicer.update_weights(proto)
        
        now = time.monotonic()
        dt = now - last_log_time
        if dt >= 10:
            curr_pushed = buffer.get_total_pushed()
            
            with servicer.weights_lock:
                version = servicer.version
            
            updates_per_sec = (step - last_log_step) / dt
            env_steps_per_sec = (curr_pushed - last_log_pushed) / dt
            print(f"""
                ===== Learner =====
                - Updates per second: {updates_per_sec:.2f}
                - Env steps per second: {env_steps_per_sec:.2f}""")
            if env_steps_per_sec != 0:
                print(f"""
                - UTD (Update to Data): {updates_per_sec / env_steps_per_sec:.2f} 
                  """)
            
            print(f"""
                ===== Step {step} =====
                - Model version: {version}
                - Buffer length: {len(buffer)}
                - Loss: {sum(past_losses) / len(past_losses):.4f}
                """)
            last_log_time, last_log_step, last_log_pushed = now, step, curr_pushed

def eval_loop(servicer: LearnerService,
              buffer: ThreadSafeReplayBuffer,
              stop_event: threading.Event,
              env_name:str = "academy_empty_goal",
              eval_interval: float = 60.0,
              eval_episodes: int = 20,
              csv_path: str | None = None):
    eval_env = football_env.create_environment(
            env_name=env_name,
            representation="simple115v2",
            rewards="scoring,checkpoints",
            write_full_episode_dumps=False
        )
    eval_agent = DQNAgent()
    best_score = (-1, float("-inf"))
    last_eval_version = -1
    start_time = time.monotonic()
    if csv_path:
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_s", "total_pushed", "version", "goal_rate", "avg_rewards"])
    try:
        while not stop_event.is_set():
            if stop_event.wait(timeout=eval_interval):
                break
            version, proto_weights = servicer.get_latest_weights()
            if version == 0 or version == last_eval_version:
                continue
            weights_dict = weights_utils.proto_to_state_dict(proto_weights)
            eval_agent.q_net.load_state_dict(weights_dict)
            elapsed = time.monotonic() - start_time
            total_pushed = buffer.get_total_pushed()
            metrics = evaluate.evaluate(eval_agent, eval_env, eval_episodes)
            last_eval_version = version
            print(f"""
                ### Evaluation ###
                - Time elapsed: {elapsed:.1f}
                - Total pushed: {total_pushed}
                - Version: {version}
                - Goal rate: {metrics["goal_rate"]:.2f}
                - Average rewards: {metrics["avg_rewards"]:.3f}
                """)
            if csv_path:
                with open(csv_path, mode="a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([elapsed, total_pushed, version, metrics["goal_rate"], metrics["avg_rewards"]])
            
            current_score = (metrics["goal_rate"], metrics["avg_rewards"])
            if current_score > best_score:
                best_score = current_score
                
                torch.save(eval_agent.q_net.state_dict(), f"checkpoints/best_{env_name}.pt")
    finally:
        eval_env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Starts a learner")
    parser.add_argument("--env-name", type=str, default="academy_empty_goal")
    parser.add_argument("--target-utd", type=float, default=0.5)
    parser.add_argument("--eval-interval", type=float, default=60.0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-csv", type=str, default=None)
    parser.add_argument("--port", type=int, default=50051)
    return parser.parse_args()



def main():
    os.makedirs("checkpoints", exist_ok=True)
    args = parse_args()
    buffer = ThreadSafeReplayBuffer(100000)
    agent = DQNAgent()
    initial_weights = weights_utils.state_dict_to_proto(agent.q_net.state_dict())
    servicer = LearnerService(buffer, initial_weights)
    
    stop_event = threading.Event()
    thread = threading.Thread(target=training_loop, args=[agent, servicer, buffer, stop_event],
                              daemon=True,
                              kwargs={"target_utd": args.target_utd})
    eval_thread = threading.Thread(target=eval_loop,
                                   kwargs={
                                       "servicer": servicer,
                                       "buffer": buffer,
                                       "stop_event": stop_event,
                                       "env_name": args.env_name,
                                       "eval_interval": args.eval_interval,
                                       "eval_episodes": args.eval_episodes,
                                       "csv_path": args.eval_csv
                                   },
                                   daemon=True)
    
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    learner_pb2_grpc.add_LearnerServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"[::]:{args.port}")
    print(f"Learner gRPC server started on [::]:{args.port}") 
    server.start()
    thread.start()
    eval_thread.start()
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        stop_event.set()
        thread.join(timeout=2)
        eval_thread.join(timeout=5)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = f"checkpoints/dqn_distributed_{timestamp}.pt"
        torch.save(agent.q_net.state_dict(), save_path)
        
        server.stop(grace=2)

if __name__ == "__main__":
    main()