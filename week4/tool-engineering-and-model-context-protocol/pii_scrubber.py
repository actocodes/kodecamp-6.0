# Custom PII Scrubber middleware
import re
from random import randint
from functools import wraps

def mask_email(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        _pattern = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"  # email regex
        _used_numbers = set()

        def map_email(arg: str, email_pattern: str = _pattern) -> str:
            _number = randint(1, 100)

            while _number in _used_numbers:
                _number = randint(1, 100)

            _used_numbers.add(_number)
            return re.sub(email_pattern, f"[email{_number}]", arg)  # noqa


        # Scrub args
        cleaned_args = [map_email(arg) for arg in args]

        # Scrub kwargs
        cleaned_kwargs = {
            k: re.sub(_pattern, "[MASKED_EMAIL]", str(v))
            for k, v in kwargs.items()
        }
        return func(*cleaned_args, **cleaned_kwargs)
    return wrapper


# Example usage
@mask_email
def send_email_tool(recipient, cc, body):
    print(f"Sending to {recipient} and copying to {cc}: {body}")
    return f"\n{'-'*60}\nEmail sent to {recipient}.\n{'-'*60}\n"

# Test cases
print("="*60)

# scrub email in args
print(
    send_email_tool(
        "john.doe@email.com", "me@email.com", "Hello World!"
    )
)

# scrub email in kwargs
print(
    send_email_tool(
        recipient="jane.doe@email.com", cc="me@email.com", body="Hello World!"
    )
)

# scrub email in args and kwargs
print(
    send_email_tool(
        "j_smith@email.com", cc="me@email.com", body="Hello World!"
    )
)

print("="*60)