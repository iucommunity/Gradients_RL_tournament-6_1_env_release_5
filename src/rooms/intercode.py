import re
import os
import random
from dotenv import load_dotenv
from datasets import load_dataset, Dataset
from huggingface_hub import snapshot_download

from .base import BaseRoom


load_dotenv()

datasets_dir = os.environ.get("MINER_DATASETS_DIR")
dataset_list = os.environ.get("MINER_DATASETS", "").split(",")

dataset_path = None
if datasets_dir and dataset_list[0]:
    for name in dataset_list:
        data_path = os.path.join(datasets_dir, name, "intercode_bigcode_combined_12k.jsonl")
        if os.path.exists(data_path):
            dataset_path = os.path.join(datasets_dir, name)
            break


_REACT_ACTION_RE = re.compile(r"execute\[(.*)\]", re.DOTALL)
GOD_DATASET_REPO = "gradients-io-tournaments/intercode_bigcode_combined_12k"
GOD_DATASET_PATH_DEV = dataset_path or f"./cache/miner_datasets/{GOD_DATASET_REPO.replace('/', '--')}"
GOD_DATASET_PATH_PROD = dataset_path or f"/cache/miner_datasets/{GOD_DATASET_REPO.replace('/', '--')}"
BASH_KEYWORDS = [
    "md5sum", "awk", "sort", "uniq", "find", "sort", "xargs", "cat", "du", "sed", "cd", "pstree", "chmod", "echo", 
    "wc", "comm", "head", "grep", "zcat", "join", "ls", "tree", "yes", "rm", "rmdir", "cp", "mv", "ln", "mkdir", 
    "paste", "diff", "df", "od", "tar", "curl", "wget", "more", "tac", "rev", "nl", "gzip", "uname", "dig", 
    "env", "bind", "mount", "who", "ping", "tr", "cut", "tee", "xargs", "ps", "kill", "top", "uptime", "free", 
    "netstat", "ifconfig", "ip", "ss", "lsof", "strace", "tcpdump", "nmap", "netcat"
]
THOUGHT_TEMPLATES = [
    " To solve this question, I will use the following commands: {}.",
    " I can use the following commands to solve the question: {}.",
    " I can use {} to solve this question.",
    " I will use {} for this task.",
    " The commands {} are useful to solve this question."
]
OBS_THOUGHT_TEMPLATES = [
    "Based on the observation, I've configured out the correct solution.",
    "I've configured.",
    "Successfully configured.",
    "The task has been successfully configured.",
    "Based on the observation, current action is correct for this question."
]
MAX_CONVS = 10
REACT_INIT_MSG = """Interact with a Bourne Shell system using Bash queries to answer a question.
Use interleaving Thought, Action, Observation steps.
Thought can reason about the current situation, and Action can be two types:
(1) execute, which executes Bash code on the Bourne Shell system
(2) submit, which indicates that the previous observation is the answer
Here are some examples.
"""
DEMO_BASH_REACT = """Question: Convert the first 16 characters in "/testbed/textfile7.txt" to a single hexadecimal value
Thought 1: I can use the `xxd` command to get a hexdump of the /textbed/textfile7.txt file
Action 1: execute[xxd -p -l 16 /testbed/textfile7.txt]
Observation 1: /bin/bash: line 1: xxd: command not found
Thought 2: Seems like xxd is not available. I can try to use `od` (octal dump) command to get a hexadecimal dump.
Action 2: execute[od -A n -t x1 -N 16 /testbed/textfile7.txt]
Observation 2:  54 65 78 74 20 66 69 6c 65 20 37 20 77 69 74 68
Thought 3: This command is showing the hexadecimal representation of the first 16 bytes, but it is not a single value.
I should try stitching together the values into one continuous string.
Action 3: execute[od -A n -t x1 -N 16 /testbed/textfile7.txt | awk '{$1=$1;print}' | tr -d ' ']
Observation 3: 546578742066696c6520372077697468
Thought 4: I've configured
Action 4: submit
Question: Calculate a list of duplicate md5 sum hashes for all the ".java" files in the /testbed directory
Thought 1: Find all files with the `.java` extension in `testbed/`, then calculate the md5hash, sort them,
filter out duplicates, and only pick the first line of the hash.
Action 1: execute[find /testbed -name "*.java" -type f -exec md5sum {} + | sort | uniq -d | cut -d' ' -f1]
Observation 1:
Thought 2: Seems like this did not produce any results. I may have to use another command instead of cut
to pick out the hashes from the output string
Action 2: execute[find /testbed -name "*.java" -type f -exec md5sum {} + | sort | uniq -Dw 32]
Observation 2: f32a3a97638afeb2ee2a15cfe335ab72  /testbed/Hello.java
f32a3a97638afeb2ee2a15cfe335ab72  /testbed/Hello1.java
f32a3a97638afeb2ee2a15cfe335ab72  /testbed/dir1/AnotherHello.java
Thought 3: This shows the output hashes and they have the same values, indicating that these files are duplicates.
However, the file names are also shown, which are not needed.
Action 3: execute[find /testbed -name "*.java" -type f -exec md5sum {} + | sort | uniq -D -w 32 | cut -c 35-]
Observation 3: /testbed/Hello.java
/testbed/Hello1.java
/testbed/dir1/AnotherHello.java
Thought 4: This shows the file names exclusively, and no longer shows the hashes. It seems that the cut
command argument may not be the best choice for selecting file names.
Action 4: execute[find /testbed -name "*.java" -type f -exec md5sum {} + | sort | uniq -D -w 32 | awk '{print $2}']
Observation 4: /testbed/Hello.java
/testbed/Hello1.java
/testbed/dir1/AnotherHello.java
Thought 5: I use the awk command instead, but instead of printing out the hashes, it still prints out the file
names. I should select a different part of the output string instead of `$2`
Action 5: execute[find /testbed -name "*.java" -type f -exec md5sum {} + | sort | uniq -D -w 32 | awk '{print $1}']
Observation 5: f32a3a97638afeb2ee2a15cfe335ab72
f32a3a97638afeb2ee2a15cfe335ab72
f32a3a97638afeb2ee2a15cfe335ab72
Thought 6: This prints out identical hashes, and based on previous observations, I know that these are hashes of
duplicates `.java` files from the `testbed/` directory. This should be correct. I will submit.
Action 6: submit
Question: print disk usage in human readable format of files or folders in /workspace
Thought 1: The `du` command is useful for printing out disk usage of a specific directory. I can use this to
display this information for the `workspace` directory
Action 1: execute[du /workspace]
Observation 1: 48\t/workspace/dir1
8\t/workspace/dir2/mysql
24\t/workspace/dir2
100\t/workspace
Thought 2: The default `du` command gives storage in a non-human readble font. I can use the -h option
of the du command to print storage size with bytes.
Action 2: execute[du -h /workspace]
Observation 2: 48K\t/workspace/dir1
8.0K\t/workspace/dir2/mysql
24K\t/workspace/dir2
100K\t/workspace
Thought 3: This gives me storage information for every folder under the workspace directory, but
I only need the storage for just the `workspace/` directory. The `-s` option should help with this.
Action 3: execute[du -sh /workspace]
Observation 3: 100K\t/workspace
Thought 4: This shows data usage in human readable format for the `workspace` directory. I am finished.
Action 4: submit
Question: Count all the lines of all php files in the /testbed directory recursively
Thought 1: I should find the paths to all php files in the testbed directory, then apply the word
count command to each path.
Action 1: execute[find /testbed -name "*.php" | xargs wc -l]
Observation 1:  1 /testbed/dir1/info.php
 1 /testbed/hello.php
 2 total
Thought 2: This shows me too much information, I only need the total number of lines. I should add up
the lines together and output a single number.
Action 2: execute[find /testbed -name "*.php" -exec wc -l {} + | awk '{total += $1} END{print total}']
Observation 2: 4
Thought 3: This total is wrong, it doesn't match the previous observation, where total is 2. I only
need to apply the word count command.
Action 3: execute[find /testbed -name "*.php" -type f -exec cat {} + | wc -l]
Observation 3: 2
Thought 4: The value is 2, which matches the initial observation that the total lines of php files in the
testbed directory is 2. I can submit.
Action 4: submit
Question: Create a hello.txt file in the /testbed directory and add the text "Hello world" to it.
Thought 1: I can first create a `hello.txt` file in the `testbed/` directory
Action 1: touch testbed/hello.txt
Observation 1:
Thought 2: I should check that the file was created successfully.
Action 2: execute[ls testbed/]
Observation 2: dir1/
dir2/
dir3/
hello.txt
files.txt
Thought 3: I can now add the "Hello world" text to the hello.txt file
Action 3: execute[echo Hello world > hello.txt]
Observation 3:
Thought 4: I should check that the text was written successfully to the hello.txt file.
Action 4: execute[cat testbed/hello.txt]
Observation 4: Hello world
Thought 5: The hello.txt file has been created successfully in the testbed/ directory, and it contains
the Hello World text. I can submit.
Action 5: submit
"""
STRATEGY = """You are action generator.
Your goal is to generate correct Thought or Action based on the question, past actions, observations and thoughts.
The response should be one of action or thought. Can't be both. And should be a single line without line breaks.
If question and thought are given, you should generate correct action.
Action format is:
When command was succeed and observation is correct, action should be "submit".
When you should execute command, action should be "execute[<bash-command>]".
If thought is not given and user prompt is ending with "Thought [tourn]:", you should generate only the thought.
In this case action should not be generated.
So Important:
- If thought is given, action must be generated.
- If thought is not given, action must not be generated.
- The response should not include words like "Thought" or "Action".
- Thought or Action SHOULD BE A SINGLE LINE without line breaks.
- Totally your response should be ONE OF thought or answer with only 1 line.
"""


def _make_thought(gold: str):
    used_commands = []
    for keyword in BASH_KEYWORDS:
        if keyword in gold:
            used_commands.append(keyword)

    if used_commands:
        return THOUGHT_TEMPLATES[random.randint(0, len(THOUGHT_TEMPLATES) - 1)].format(", ".join(used_commands))
    return ""

def _make_response(query: str, gold: str):
    action_last_idx = query.rfind("Action")
    thought_last_idx = query.rfind("Thought")
    if action_last_idx == -1 and thought_last_idx == -1:
        thought = "Thought 1:" + _make_thought(gold)
        response = thought + "\nAction 1: execute[{}]".format(gold)
    elif thought_last_idx < action_last_idx:
        response = " execute[{}]".format(gold)
    else:
        thought = _make_thought(gold)
        response = thought

    return response

def _make_completion(question: str, response: str):
    assistant = _make_response(question, response)
    completion = f"""Question: {question}
{assistant}
Observation 1: <output of the executed command>
Thought 2: {OBS_THOUGHT_TEMPLATES[random.randint(0, len(OBS_THOUGHT_TEMPLATES) - 1)]}
Action 2: submit
"""

    return completion

def _make_final_completion(question: str, response: str, mode: int):
    match(mode):
        case 0:
            return f"""Question: {question}
Thought 1:""", 0
        case 1:
            return f"""Question: {question}
Thought 1: {_make_thought(response)}
Action 1:""", 1
        case 2:
            return f"""Question: {question}
{_make_response(question, response)}
Observation 1: <output of the executed command>
Thought 2:""", 2
        case 3:
            return f"""Question: {question}
{_make_response(question, response)}
Observation 1: <output of the executed command>
Thought 2: {OBS_THOUGHT_TEMPLATES[random.randint(0, len(OBS_THOUGHT_TEMPLATES) - 1)]}
Action 2:""", 3

def make_conversations(questions: list[str], responses: list[str]):
    user_message = REACT_INIT_MSG + DEMO_BASH_REACT
    for question, response in zip(questions[:-1], responses[:-1]):
        user_message += _make_completion(question, response)
    
    conversations = []
    for mode in range(4):
        last_completion, mode = _make_final_completion(questions[-1], responses[-1], mode)
        match(mode):
            case 0:
                assistant_message = _make_response(last_completion, responses[-1])
            case 1:
                assistant_message = _make_response(last_completion, responses[-1])
            case 2:
                assistant_message = f""" {OBS_THOUGHT_TEMPLATES[random.randint(0, len(OBS_THOUGHT_TEMPLATES) - 1)]}"""
            case 3:
                assistant_message = " submit"
    
        conversations.append([
            {"role": "user", "content": user_message + last_completion},
            {"role": "assistant", "content": assistant_message},
        ])

    return conversations

def _load_raw_god_dataset():
    """Download (once) and load the shared GOD environment training dataset."""
    if os.path.exists(GOD_DATASET_PATH_PROD):
        return load_dataset(
            GOD_DATASET_PATH_PROD,
            data_files="intercode_bigcode_combined_12k.jsonl",
        )["train"]
    elif os.path.exists(GOD_DATASET_PATH_DEV):
        return load_dataset(
            GOD_DATASET_PATH_DEV,
            data_files="intercode_bigcode_combined_12k.jsonl",
        )["train"]
    else:
        print(f"[INFO] Downloading dataset from Hugging Face: {GOD_DATASET_REPO}")
        snapshot_download(
            repo_id=GOD_DATASET_REPO,
            local_dir=GOD_DATASET_PATH_DEV,
            repo_type="dataset",
        )
    return load_dataset(
        GOD_DATASET_PATH_DEV,
        data_files="intercode_bigcode_combined_12k.jsonl",
    )["train"]

def filter_god_dataset():
    try:
        raw_dataset = _load_raw_god_dataset()
    except Exception as e:
        print(f"[WARN] Failed to load Intercode GOD dataset: {e}")
        raw_dataset = Dataset.from_list([])
    rows = []
    for item in raw_dataset:
        question = item["instruction"]
        response = item["response"]
        if not question or not response:
            continue
        if not "```" in response and any(cmd in response for cmd in BASH_KEYWORDS):
            rows.append({"question": question, "response": response})
    
    return rows


DATASET_ROWS = filter_god_dataset()


def generate_expert_conversations():
    # is_len_1 = random.randint(0, 1) == 0
    # if is_len_1:
    #     rand_length = 1
    # else:
    #     rand_length = random.randint(1, min(len(DATASET_ROWS) - 1, MAX_CONVS))
    rand_length = 1
    selected_rows = random.sample(DATASET_ROWS, rand_length)
    questions = [row["question"] for row in selected_rows]
    responses = [row["response"] for row in selected_rows]

    return make_conversations(questions, responses)


class IntercodeState:
    def __init__(
        self
    ):
        self.reward = 0.0

    def update_reward(self, new_reward):
        self.reward = new_reward

    def rewards(self):
        return [self.reward, self.reward]


class IntercodeRoom(BaseRoom):
    def __init__(
        self,
        model,
        tokenizer,
        seed: int = 42,
        opponent: str = "mcts",
        mcts_config: tuple[int, int] | None = (500, 10)
    ):
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            seed=seed,
            opponent=opponent,
            mcts_config=mcts_config
        )

    @property
    def environment_name(self) -> str:
        return "intercode"

    def reset(self):
        convs = generate_expert_conversations()
        self._conversation = random.choice(convs)
        self._state = IntercodeState()
        self._is_done = False

    def get_prompt(self, use_strategy = False):
        if use_strategy:
            return [
                {"role": "system", "content": STRATEGY},
                self._conversation[-2]
            ]
    
        return [
            self._conversation[-2]
        ]

    def calc_rewards(self, actions):
        rewards = []
        for action in actions:
            if not action.strip():
                # No action
                rewards.append(-1.0)
            elif len(action.split("\n")) > 1:
                # Not single line
                rewards.append(-1.0)
            elif self._conversation[-2]["content"].endswith("Thought 1:") or \
               self._conversation[-2]["content"].endswith("Thought 2:"):
                if not "Action" in action:
                    # Thought only
                    rewards.append(1.0)
                else:
                    rewards.append(-1.0)
            elif self._conversation[-2]["content"].endswith("Action 1:"):
                rewards.append(self.check_action(action.strip()))
            else:
                if action.strip() == "submit":
                    rewards.append(1.0)
                else:
                    rewards.append(-1.0)

        return rewards

    def check_action(self, action_str):
        matches = _REACT_ACTION_RE.findall(action_str)
        if matches and matches[0].strip():
            return 1.0
        return -1.0

    def step(self, action):
        reward = self.calc_rewards([action])[0]
        self._state.update_reward(reward)
        self._is_done = True
        return reward