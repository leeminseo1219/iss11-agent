def should_stop(
    is_final: bool,
    step_count: int,
    has_useful_info: bool = False,
    max_steps: int = 6
):
    """
    ReAct 진행 중 종료 여부를 판단한다.
    """

    # 최종 답변이 생성되었으면 종료
    if is_final:
        return True, "FINAL_ANSWER"

    # 충분한 정보가 확보되었으면 조기 종료
    if has_useful_info:
        return True, "SUFFICIENT_INFO"

    # 최대 반복 횟수에 도달하면 종료
    if step_count >= max_steps:
        return True, "MAX_STEPS"

    return False, "CONTINUE"
