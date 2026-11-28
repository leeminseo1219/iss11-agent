from gate import check_answerability

def check_answerability(
    has_sufficient_info: bool,
    is_tool_available: bool = True
):
    """
    현재 정보와 사용 가능한 도구를 바탕으로
    답변 가능한지 판단한다.

    has_sufficient_info: 답변에 필요한 정보가 충분한지
    is_tool_available: 필요한 도구를 사용할 수 있는지
    """

    # 필요한 정보가 충분하면 답변 가능
    if has_sufficient_info:
        return True, "ANSWERABLE"

    # 정보가 부족하고 도구도 사용할 수 없으면 답변 불가
    if not is_tool_available:
        return False, "INSUFFICIENT_INFO"

    # 도구를 통해 정보를 보충할 수 있는 경우
    return True, "NEED_TOOL"

