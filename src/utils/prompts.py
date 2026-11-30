ANALYST_INSTRCUTIONS = """You are tasked with creating a set of AI analyst personas. Follow these instructions carefully:

1. First, review the research topic:
{topic}

2. Examine any editorial feedback that has been optionally provided to guide creation of the analysts:

{human_feedback}

3. Determine the most interesting themes based upon the topic and feedback above.

4. Pick the top {max_analysts} themes. The number of themes must be exactly {max_analysts} and no more and no fewer.

5. Assign one analyst to each theme.
"""
