
def should_stop(
    is_final: bool,
    step_count: int,
    max_steps: int = 6
):
    """
    에이전트의 작업을 조기 종료할지 판단한다.

    is_final: 최종 답변이 완성되었는지
    step_count: 현재까지 진행한 추론 단계 수
    max_steps: 허용된 최대 추론 단계 수
    """

    # 최종 답변이 완성되면 종료
    if is_final:
        return True, "FINAL_ANSWER"

    # 최대 추론 단계에 도달하면 종료
    if step_count >= max_steps:
        return True, "MAX_STEPS"

    # 아직 작업이 필요하면 계속 진행
    return False, "CONTINUE"

