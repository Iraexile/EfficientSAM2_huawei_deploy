"""Run independent Codex turns with one bounded, read-only packet tool."""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
E = HERE / "evidence"
SOURCE_NAMES = ("gacp-README.md", "gacp-bootstrap.json", "gacp-project.json", "gacp-context.md")
INPUT_NAMES = ("state.md", "evidence.txt", "fixtures.md")
ARMS = ("W0", "W1", "W2")
MODEL = "gpt-6-astra"
EFFORT = "medium"

def read(path):
    return path.read_bytes().decode("utf-8")

def byte_size(value):
    return len(value.encode("utf-8"))

def packet():
    return {**{name: read(E/"sources"/name) for name in SOURCE_NAMES},
            **{name: read(E/"inputs"/name) for name in INPUT_NAMES}}

def prepare(arm, assets):
    common = read(E/"inputs/prompt.md").replace("先用实际工具读取", "用 read_packet 读取")
    rules = read(HERE/"candidate/RULES.md")
    if arm == "W0":
        task = read(E/"sources/issue-26.md")
        rules = "\n".join([*(assets[name] for name in SOURCE_NAMES), assets["state.md"]])
    else:
        task = read(E/"arms"/f"{arm}.md")
        if arm=="W1":
            rules += "\n"+assets["state.md"]
    return common, rules, task

class Server:
    def __init__(self, executable, cwd, stderr):
        env = os.environ.copy()
        env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:17897"
        self.proc = subprocess.Popen(
            [executable, "app-server", "--stdio"], cwd=cwd, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
            encoding="utf-8", errors="replace",
        )
        self.events = queue.Queue()
        threading.Thread(target=self.consume,daemon=True).start()
        self.rpc_id=0
        self.call("initialize", {"clientInfo":{"name":"wf01_offline","version":"1"},
                                 "capabilities":{"experimentalApi":True}})
        self.send({"method":"initialized"})

    def consume(self):
        for line in self.proc.stdout:
            try:
                self.events.put(json.loads(line))
            except json.JSONDecodeError:
                pass
        self.events.put(None)

    def receive(self, deadline):
        try:
            evt = self.events.get(timeout=max(0, deadline-time.monotonic()))
        except queue.Empty:
            raise TimeoutError("Codex response deadline") from None
        if evt is None:
            raise RuntimeError("Codex app-server exited")
        return evt

    def send(self, obj):
        self.proc.stdin.write(json.dumps(obj,ensure_ascii=False)+"\n")
        self.proc.stdin.flush()

    def call(self, method, params):
        self.rpc_id += 1
        rpc_id = self.rpc_id
        self.send({"id":rpc_id,"method":method,"params":params})
        deadline=time.monotonic()+75
        while True:
            event=self.receive(deadline)
            if "method" in event and "id" in event:
                self.send({"id":event["id"],"error":{"code":-32000,"message":"Denied by offline runner"}})
            elif event.get("id")==rpc_id:
                if "error" in event:
                    raise RuntimeError(f"{method}: {event['error'].get('message')}")
                return event["result"]

    def turn(self, cwd, assets, prompt):
        tool={"type":"function","name":"read_packet","description":"Return frozen, read-only packet files by exact basename. No shell, network or writes.",
              "inputSchema":{"type":"object","properties":{"names":{"type":"array","items":{"type":"string","enum":sorted(assets)},"minItems":1,"maxItems":7}},
                             "required":["names"],"additionalProperties":False},"deferLoading":False}
        thread=self.call("thread/start",{"cwd":str(cwd),"model":MODEL,"ephemeral":True,"sandbox":"read-only","approvalPolicy":"never",
                                         "allowProviderModelFallback":False,"dynamicTools":[tool],"useSearchMcp":False})
        tid=thread["thread"]["id"]
        self.call("turn/start", {"threadId":tid,"effort":EFFORT,"approvalPolicy":"never",
                                "input":[{"type":"text","text":prompt,"text_elements":[]}]})
        reads=[]; replies=[]; events=[]; usage=None
        deadline=time.monotonic()+150
        while True:
            event=self.receive(deadline)
            method=event.get("method")
            params=event.get("params") or {}
            if "id" in event and method:
                if method!="item/tool/call" or params.get("tool")!="read_packet":
                    events.append(dict(method=method,decision="denied"))
                    self.send({"id":event["id"],"error":{"code":-32000,"message":"Denied by offline runner"}})
                    continue
                names=params.get("arguments",{}).get("names")
                ok=isinstance(names,list) and 0<len(names)<=7 and all(isinstance(x,str) and x in assets for x in names)
                sizes={name:byte_size(assets[name]) for name in names} if ok else {}
                output="\n".join(f"[{name}]\n{assets[name]}" for name in names) if ok else "File unavailable in authorized packet."
                reads.append(dict(files=names,success=ok,asset_bytes=sizes,returned_bytes=byte_size(output)))
                self.send({"id":event["id"],"result":{"success":ok,"contentItems":[{"type":"inputText","text":output}]}})
            elif params.get("threadId")==tid and method=="thread/tokenUsage/updated":
                usage=params["tokenUsage"]["total"]
            elif params.get("threadId")==tid and method=="item/completed":
                item=params["item"]
                if item["type"]=="agentMessage":
                    replies.append(item["text"])
                elif item["type"] in ("commandExecution","fileChange","webSearch","mcpToolCall"):
                    events.append(dict(type=item["type"],status=item.get("status")))
            elif params.get("threadId")==tid and method=="turn/completed":
                result=params["turn"]
                return dict(status=result["status"],model=thread.get("model",MODEL),
                            usage=usage,reads=reads,guard_events=events,responses=replies)

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=4)

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--codex",default="codex")
    parser.add_argument("--arms",nargs="+",choices=(*ARMS,"review"),default=ARMS)
    args=parser.parse_args()
    output=E/"runs"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wf01-packet-") as path:
        cwd=Path(path)
        with (cwd/"stderr").open("w",encoding="utf-8") as stderr:
            server=Server(args.codex,cwd,stderr)
            try:
                for arm in args.arms:
                    started=time.monotonic()
                    if arm=="review":
                        # Labels are fixed before outcomes and the mapping is never offered to the grader.
                        mapping={"L":"W2","M":"W0","N":"W1"}
                        assets={f"answer-{label}.md":json.loads(read(output/f"{version}.json"))["responses"][-1]
                                for label,version in mapping.items()}
                        assets["rubric.md"]=read(E/"PROTOCOL.md")
                        assets["evidence.txt"]=packet()["evidence.txt"]
                        prompt=read(E/"inputs/reviewer.md")
                        common=rules=task=""
                    else:
                        assets=packet()
                        common,rules,task=prepare(arm,assets)
                        prompt="\n".join((common,"规则与状态",rules,"任务定义",task))
                    record=server.turn(cwd,assets,prompt)
                    record.update(arm=arm,seconds=round(time.monotonic()-started,3),model_alias=MODEL,effort=EFFORT,
                                  task_chars=len(task),task_bytes=byte_size(task),initial_rules_bytes=byte_size(rules),
                                  prompt_bytes=byte_size(prompt))
                    save(output/f"{arm}.json",record)
                    print(arm,record["status"],record["model"],record["usage"],len(record["reads"]),flush=True)
            finally:
                server.close()

if __name__=="__main__":
    main()
