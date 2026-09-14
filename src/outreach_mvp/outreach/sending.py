"""Optional standard-library SMTP transport, disabled unless explicitly configured."""

from dataclasses import dataclass
from email.message import EmailMessage
import os
import smtplib
import ssl

from outreach_mvp.campaigns.store import CampaignError


@dataclass(frozen=True)
class SenderSettings:
    enabled: bool = False
    host: str = ""
    port: int = 587
    username: str = ""
    password: str = ""
    from_address: str = ""
    sender_name: str = ""
    postal_address: str = ""

    @classmethod
    def from_environment(cls):
        return cls(enabled=os.getenv("OUTREACH_ALLOW_SEND") == "1", host=os.getenv("OUTREACH_SMTP_HOST", ""),
            port=int(os.getenv("OUTREACH_SMTP_PORT", "587")), username=os.getenv("OUTREACH_SMTP_USER", ""),
            password=os.getenv("OUTREACH_SMTP_PASSWORD", ""), from_address=os.getenv("OUTREACH_FROM_EMAIL", ""),
            sender_name=os.getenv("OUTREACH_SENDER_NAME", ""), postal_address=os.getenv("OUTREACH_POSTAL_ADDRESS", ""))


class SMTPEmailSender:
    def __init__(self, settings: SenderSettings):
        self.settings = settings

    @property
    def ready(self):
        s = self.settings
        return s.enabled and all((s.host, s.from_address, s.sender_name, s.postal_address))

    def message(self, draft, part=0):
        item = draft.message if part == 0 else draft.followups[part-1]
        message = EmailMessage()
        message["To"] = draft.recipient
        message["From"] = self.settings.from_address or "operator@localhost"
        message["Subject"] = item.subject
        message["Message-ID"] = f"<{draft.id}.{part}@outreach.local>"
        signature = "\n\n" + self.settings.sender_name + "\n" + self.settings.postal_address if self.settings.sender_name else ""
        message.set_content(item.body + signature + "\n\nIf this is not relevant, reply 'unsubscribe' and I will not follow up.")
        return message

    def send(self, draft, part=0):
        if not self.ready:
            raise CampaignError("Sending is disabled or sender configuration is incomplete")
        message = self.message(draft, part)
        try:
            with smtplib.SMTP(self.settings.host, self.settings.port, timeout=30) as client:
                client.starttls(context=ssl.create_default_context())
                if self.settings.username:
                    client.login(self.settings.username, self.settings.password)
                refused = client.send_message(message)
                if refused:
                    raise CampaignError("Recipient was not accepted")
        except (smtplib.SMTPException, OSError) as exc:
            raise CampaignError("SMTP delivery attempt failed; inspect mailbox before retrying") from exc
