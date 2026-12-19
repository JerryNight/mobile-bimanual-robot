#!/usr/bin/env python3
"""任务状态机（纯逻辑，不依赖 ROS / MoveIt，好测）。

状态：
    IDLE            刚启动，准备去工位 A 看
    A_LOOK          工位 A：等感知给出一个可抓的目标
    A_PICK          工位 A：抓起来 -> 放进收纳筐
    DRIVE_TO_B      自己开到工位 B（没有导航层之前的"笨导航"）
    B_LOOK          工位 B：等感知给出一个可抓的目标
    B_PICK          工位 B：抓起来 -> 放到托盘上
    DONE            全部完成
    ABORT           失败收场（张爪 + 回 STOW）

每个状态执行完会返回 (outcome, detail)：
    'ok'      这一步成功 -> 按 next 走
    'retry'   这一步没成但可以重来（比如没看到目标 / 抓空了）
    'fail'    不可恢复 -> ABORT
"""

from enum import Enum


class State(Enum):
    IDLE = 'IDLE'
    A_LOOK = 'A_LOOK'
    A_PICK = 'A_PICK'
    DRIVE_TO_B = 'DRIVE_TO_B'
    B_LOOK = 'B_LOOK'
    B_PICK = 'B_PICK'
    DONE = 'DONE'
    ABORT = 'ABORT'


# 正常流：状态 -> OK 之后去哪
NEXT_ON_OK = {
    State.IDLE: State.A_LOOK,
    State.A_LOOK: State.A_PICK,
    State.A_PICK: State.DRIVE_TO_B,
    State.DRIVE_TO_B: State.B_LOOK,
    State.B_LOOK: State.B_PICK,
    State.B_PICK: State.DONE,
}

# 重试时回到哪个状态（从当前状态往回退一步）
RETRY_TO = {
    State.A_LOOK: State.A_LOOK,
    State.A_PICK: State.A_LOOK,     # 抓失败 -> 重新看一眼再抓
    State.B_LOOK: State.B_LOOK,
    State.B_PICK: State.B_LOOK,
}


class TaskStateMachine:
    """只负责"状态怎么转"，不负责"怎么去做"。"""

    def __init__(self, max_retries=2):
        self.state = State.IDLE
        self.max_retries = max_retries
        self.retries = {state: 0 for state in State}
        self.history = []

    def advance(self, outcome, detail=''):
        """输入当前状态的执行结果，返回下一个状态。"""
        self.history.append((self.state.name, outcome, detail))
        if outcome == 'ok':
            self.retries[self.state] = 0
            self.state = NEXT_ON_OK.get(self.state, State.DONE)
        elif outcome == 'retry':
            back = RETRY_TO.get(self.state)
            if back is None:
                self.state = State.ABORT
            else:
                self.retries[self.state] += 1
                if self.retries[self.state] > self.max_retries:
                    self.state = State.ABORT
                else:
                    self.state = back
        else:
            self.state = State.ABORT
        return self.state

    def is_finished(self):
        return self.state in (State.DONE, State.ABORT)