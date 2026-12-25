"""Ask the agent one question about the dev corpus: the same as the contract-qa command (src/contract_qa/cli.py).

    uv run scripts/ask.py "Which law governs the agency agreement between MICOA and Stratton, Cheeseman & Walsh?"

Costs API calls.
"""

from contract_qa.cli import main

if __name__ == "__main__":
    main()
