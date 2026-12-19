"""
build_runbooks.py  (reconstructed)

Rebuilds the 40 runbook YAML files in data/runbooks from the data below.
This file was reverse-engineered from the current YAML files, so running it
reproduces them. It follows the structure of the original script: the CATS
and ACTIONS tables, the rb() helper, then one rb() call per runbook.

Differences from the original script (the YAML files changed after the first build):
  - extra pre_checks, must_mention and escalation_note were added to some runbooks
  - aliases were added to every runbook
  - a verification block (status, checked_against, notes) was added to every runbook

Usage:
    python src/generation/build_runbooks.py   # run from the project root; writes to data/runbooks
    python src/generation/build_runbooks.py --out some/dir
"""
import os, sys, yaml

ROOT = os.getcwd()  # run from the project root (the it-triage-thesis folder)
L = lambda s: [x.strip() for x in s.split("|")]

CATS = {
    "PWD": ("Password and MFA", "Identity"),
    "ACC": ("Account lockout and access requests", "Identity"),
    "VPN": ("VPN and remote access", "Network"),
    "NET": ("Wi-Fi and network", "Network"),
    "EML": ("Email and calendar", "Messaging"),
    "SFT": ("Software install and licenses", "Desktop support"),
    "HW": ("Laptop hardware", "Hardware"),
    "PRT": ("Printers and peripherals", "Desktop support"),
    "COL": ("Collaboration tools", "Collaboration"),
    "DRV": ("Shared drives and file access", "Storage"),
    "APP": ("Internal application errors", "App support"),
    "SEC": ("Security reports", "Security"),
}

# action name: (what it does, needs approval)
ACTIONS = {
    "send_instructions": ("Send the user a step-by-step message", False),
    "send_password_reset_link": ("Send a self-service reset link to the registered recovery address", False),
    "unlock_account": ("Unlock an account locked by failed sign-ins", False),
    "check_service_status": ("Read the status of a shared service", False),
    "request_access_approval": ("Create an approval request to the manager or resource owner", True),
    "push_software_install": ("Push an approved package to the user's device", True),
    "create_hardware_request": ("Open a hardware repair or replacement request", True),
    "assign_to_team": ("Route the ticket to an owning team queue", False),
}

R = []
def rb(num, key, title, applies, pre, steps, actions, esc, auto=True,
       escalation_note=None, must_mention=None, verification=None, aliases=None):
    """Build one runbook dict (id RB-<key>-<num>) with its category, owner, steps and escalation rules."""
    d = dict(
        id=f"RB-{key}-{num:02d}", title=title, category=CATS[key][0], owner=CATS[key][1],
        applies_when=applies, pre_checks=L(pre), steps=L(steps),
        allowed_actions=L(actions) if actions else [], escalate_if=L(esc), auto_resolvable=auto)
    if escalation_note: d["escalation_note"] = escalation_note
    d["verification"] = verification
    if must_mention: d["must_mention"] = must_mention
    d["aliases"] = aliases
    R.append(d)


# Password and MFA
rb(1, 'PWD', 'Forgotten password', 'User forgot their password and cannot sign in', 'Account is not locked|Account is not an admin or privileged account|User has access to their recovery email or phone|Self-service reset is enabled by the organization and the user has registered recovery details', 'Direct the user to the self-service password reset page|Send a reset link to the registered recovery address|Ask the user to choose a new password that meets policy|Ask the user to sign in and confirm it works', 'send_password_reset_link|send_instructions', 'User cannot access the recovery email or phone|Reset link fails twice|Ticket mentions an admin or privileged account|Reset page says the account is not enabled for self-service reset or is not registered|Password is managed on-premises and cannot be reset online',
   must_mention='that they cannot remember their password, without saying the account is locked',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Support: Register the password reset verification method for a '
                        'work or school account | '
                        'https://support.microsoft.com/accounts-billing/work-school/register-the-password-reset-verification-method-for-a-work-or-school-account',
                        'Microsoft Support: How to reset a forgotten password for a Microsoft work or '
                        'school account | '
                        'https://support.microsoft.com/article/23dde81f-08bb-4776-ba72-e6b72b9dda9e',
                        'Microsoft Support: Forgot password to sign in to Microsoft 365, Intune, or '
                        'Azure | https://support.microsoft.com/kb/2606983'],
    'notes': 'Official docs say self-service reset needs admin enablement and prior registration, and '
             'some on-premises-managed passwords cannot be reset online. Added both as pre-check and '
             'escalation.'},
   aliases=['forgot my password', 'cannot remember my password', 'do not remember my login password', 'need a password reset link', 'password not working, need a new one', 'reset my password'])
rb(2, 'PWD', 'Expired password', 'Sign-in shows that the password has expired', 'User is on the office network or VPN|Account is not locked', 'Open the self-service password change page|Set a new password that meets policy|Update the saved password on phone and mail apps|Sign out and sign in again', 'send_instructions|send_password_reset_link', 'Change is rejected even though the password meets policy|Account locks again after the change',
   must_mention='that the system says their password has expired',
   verification={'status': 'unverified',
    'checked_against': [],
    'notes': 'Drafted from general IT knowledge. Not yet checked against public documentation.'},
   aliases=['password expired', 'system says I must change my password', 'told to update my password', 'password change required at login', 'password has run out', 'password is due for renewal'])
rb(3, 'PWD', 'MFA code not arriving', 'User does not receive the MFA text or call', 'Phone has signal|Registered phone number is correct|Phone date and time are set to automatic', 'Wait 60 seconds and request one new code only, because repeated requests can cause a temporary block|Check the phone is not blocking texts from unknown numbers|Switch to another registered method such as the authenticator app or a code in a signed-in mail app|Retry sign-in', 'send_instructions', 'No registered method works, an admin must require MFA re-registration|Registered phone number is wrong or outdated|Several users do not receive codes at the same time',
   verification={'status': 'checked_community_answers',
    'checked_against': ['Microsoft Learn Q&A (community answer): Authenticator app not getting code | '
                        'https://learn.microsoft.com/en-ca/answers/questions/5826110/authenticator-app-not-getting-code'],
    'notes': 'Source is a Microsoft Learn Q&A answer (not a formal doc page). Added the warning about '
             'repeated code requests, unknown-sender text blocking and alternate methods. Added after '
             'reviewing generated tickets (design choice, not from public documentation).'},
   aliases=['did not get the verification code', 'text message code not coming', 'authenticator code not received', 'no sms for login', 'waiting for the one time passcode', 'code never arrives on my phone'])
rb(4, 'PWD', 'MFA device lost or replaced', 'User has a new phone or lost the old one and cannot approve MFA', 'User can describe the old device|Backup method is checked', 'Ask whether another registered method works or Authenticator cloud backup was turned on before the old phone was wiped|Explain that the help desk or an admin must clear the MFA methods after verifying identity|Explain that all old methods are removed and new ones are registered at the next sign-in|Route the ticket to the Identity team for verified re-registration', 'send_instructions|assign_to_team', 'Always requires identity verification by a human|User asks for a reset without verification',
   auto=False,
   verification={'status': 'checked_community_answers',
    'checked_against': ['Microsoft Learn Q&A (community answer): New phone, Authenticator codes | '
                        'https://learn.microsoft.com/answers/a/12897701',
                        'Microsoft Learn Q&A (community answer): Not receiving a code to log in | '
                        'https://learn.microsoft.com/answers/a/12914621'],
    'notes': 'Sources agree that a lost-device case with no alternate method needs an admin-side MFA '
             'reset. Authenticator settings do not move to a new phone automatically unless cloud '
             'backup was used.'},
   aliases=['got a new phone and cannot approve login', 'lost my phone with the authenticator app', 'changed my phone number', 'old phone was reset, now stuck at approval', 'authenticator app needs to move to a new device', 'cannot approve the sign-in prompt anymore'])

# Account lockout and access requests
rb(1, 'ACC', 'Account locked after failed sign-ins', 'User is locked out after too many wrong password attempts', 'Lockout is not flagged by Security|No other lockouts in the last 24 hours', 'Check whether an old saved password on a phone, mail app or other device keeps retrying|Wait for the automatic lockout to expire, or let the user use self-service reset to clear it|Unlock the account if the policy allows|Ask the user to sign in on one device only|Confirm access works', 'unlock_account|send_instructions', 'Lockout repeats within 24 hours or from an unfamiliar location, which can mean an attack|Account is flagged by Security|Sign-in attempts came from unknown locations|Several users are locked out at the same time',
   must_mention='that the account is locked or locked out after failed sign-in attempts',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Learn: Protect user accounts from attacks with Microsoft Entra '
                        'smart lockout | '
                        'https://learn.microsoft.com/en-us/entra/identity/authentication/howto-password-smart-lockout',
                        'Microsoft docs mirror: Troubleshoot account lockout (Entra Domain Services) '
                        '| '
                        'https://docs.azure.cn/en-us/entra/identity/domain-services/troubleshoot-account-lockout'],
    'notes': 'Microsoft docs say repeated lockouts lengthen the lockout period, self-service reset '
             'can clear it, and old saved passwords are a common cause. Microsoft pages differ on '
             'whether an admin can unlock early, so the unlock tool is a simulated action here. Added '
             'after reviewing generated tickets (design choice, not from public documentation).'},
   aliases=['account is locked', 'locked out after wrong password', 'too many failed attempts', 'locked out of my laptop login', 'account disabled after sign-in attempts', 'please unlock my account'])
rb(2, 'ACC', 'Shared mailbox or group access', 'User needs access to a shared mailbox, distribution list or team group', 'Exact group or mailbox name is known|Business reason is stated', 'Confirm the exact group or mailbox name|Confirm the business need|Send an approval request to the resource owner|After approval, tell the user it can take up to 60 minutes, then to fully close and reopen Outlook|If access was given through a group, the mailbox may need to be added manually, or opened in Outlook on the web', 'request_access_approval|send_instructions', 'Group holds finance, HR or restricted data|Approver does not respond within 2 working days|Name does not match any known group|Mailbox still does not open after the propagation window',
   must_mention='the name of the shared mailbox or group they want access to (they are asking to be added, not reporting a login error)',
   verification={'status': 'checked_community_answers',
    'checked_against': ['Microsoft Learn Q&A (community answer): New shared mailboxes not appearing '
                        'in classic Outlook | '
                        'https://learn.microsoft.com/en-us/answers/questions/5870683/new-shared-mailboxes-are-not-appearing-for-users-i',
                        'Microsoft Learn Q&A (community answer): Shared mailbox not auto-mapping | '
                        'https://learn.microsoft.com/en-us/answers/questions/5608279/shared-mailbox-in-exchange-online-not-auto-mapping'],
    'notes': 'Community answers on Microsoft Learn and help-desk pages agree on the 60-minute '
             'propagation window and that group-based access does not auto-add the mailbox in classic '
             'Outlook.'},
   aliases=['need access to a shared mailbox', 'add me to the team group', 'cannot see the shared inbox', 'join the distribution list', 'access to our team mailbox', 'added to a group but it is not showing'])
rb(3, 'ACC', 'New joiner access setup', 'New employee cannot reach standard tools on or after the first day', 'Employee record exists|Start date has passed', 'Confirm the employee record and role|Request the standard role access bundle|Ask the user to sign in and check each core tool|Confirm completion', 'request_access_approval|send_instructions', 'No employee record found|Role needs non-standard access',
   must_mention='that they just joined or started recently and cannot reach the standard tools they were told to expect',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['just started', 'new joiner', 'first week at the company', 'joined recently', 'account was not ready when I arrived', 'cannot reach any of the standard tools', 'nothing set up for me on my first day'])
rb(4, 'ACC', 'Business application access request', 'User needs access to an internal business application', 'Application name is known|Application is in the access catalog', 'Identify the application and role requested|Confirm it is in the access catalog|Send an approval request to the manager|Tell the user to expect access within one working day after approval', 'request_access_approval|send_instructions', 'Application is not in the catalog|Requested role is privileged or admin|Manager is unknown',
   must_mention='the name of the application and that they are asking to be given access as a new request, not reporting a login error',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['need access to an application', 'please give me access to the app', 'request access to a business system', 'add me as a user', 'new access request for a tool', 'want permission to use a system'])

# VPN and remote access
rb(1, 'VPN', 'VPN will not connect', 'User cannot connect to the corporate VPN but the internet works', 'Internet works|VPN client is installed|Account is not locked', 'Check the VPN service status|Restart the VPN client|Clear the cached profile and sign in again|Check that a firewall or antivirus is not blocking the VPN client|Approve the MFA prompt|Test on a different network such as a phone hotspot', 'check_service_status|send_instructions', 'Error persists after all steps|Service status shows an outage|Several users report the same problem',
   escalation_note='When escalating, include when the problem started, whether others are affected, the steps already tried, and the exact error text or a screenshot',
   verification={'status': 'checked_generic_guides_only',
    'checked_against': ['ISCTE-IUL IT: VPN troubleshooting guide (university guide, not vendor) | '
                        'https://informatica.iscte-iul.pt/?p=91863',
                        'Cycle.io: VPN troubleshooting guide (generic) | '
                        'https://cycle.io/learn/vpn-troubleshooting'],
    'notes': 'Added firewall check. Escalation note added from the ISCTE guide.'},
   aliases=['vpn not connecting', 'cannot connect to the vpn', 'vpn fails when I try to connect', 'secure connection fails', 'stuck on connecting', 'cannot reach internal systems from home'])
rb(2, 'VPN', 'VPN slow or disconnecting', 'VPN connects but is slow or drops repeatedly', 'User is working remotely|Other internet use works', 'Check local internet speed|Move closer to the router or use a wired connection|Close heavy downloads and video streams|Reconnect to a different VPN gateway', 'check_service_status|send_instructions', 'Problem persists on more than one network|Several users report drops at the same time',
   escalation_note='When escalating, include when the problem started, whether others are affected, the steps already tried, and the exact error text or a screenshot',
   verification={'status': 'checked_generic_guides_only',
    'checked_against': ['ISCTE-IUL IT: VPN troubleshooting guide (university guide, not vendor) | '
                        'https://informatica.iscte-iul.pt/?p=91863',
                        'Cycle.io: VPN troubleshooting guide (generic) | '
                        'https://cycle.io/learn/vpn-troubleshooting'],
    'notes': 'Existing steps match generic guides (change server, reduce load). No vendor-specific '
             'source used.'},
   aliases=['vpn keeps dropping', 'vpn disconnects every few minutes', 'vpn is very slow', 'connection drops while on the vpn', 'vpn lags', 'keeps getting kicked off the vpn'])
rb(3, 'VPN', 'VPN certificate or profile error', 'VPN shows a certificate, profile or trust error', 'Device date and time are correct|Device is company managed', 'Check the device date, time and time zone|Remove the old VPN profile|Download a fresh profile from the self-service portal|Restart the device and reconnect', 'send_instructions', 'Device is not enrolled in management|Certificate error affects many users',
   escalation_note='When escalating, include when the problem started, whether others are affected, the steps already tried, and the exact error text or a screenshot',
   verification={'status': 'checked_generic_guides_only',
    'checked_against': ['ISCTE-IUL IT: VPN troubleshooting guide (university guide, not vendor) | '
                        'https://informatica.iscte-iul.pt/?p=91863',
                        'Cycle.io: VPN troubleshooting guide (generic) | '
                        'https://cycle.io/learn/vpn-troubleshooting'],
    'notes': 'Generic guides only. Certificate and profile handling is vendor-specific and was not '
             'verified.'},
   aliases=['vpn trust error', 'certificate error when connecting', 'vpn profile is broken', 'not trusted warning on the vpn', 'profile missing or corrupt', 'security certificate problem on connection'])
rb(4, 'VPN', 'VPN client install or update', 'User needs the VPN client installed or updated', 'Device is company managed|Operating system is supported', 'Confirm the device is managed and supported|Push the approved VPN client package|Ask the user to restart the device|Guide the first sign-in', 'push_software_install|send_instructions', 'Install fails twice|Operating system is not supported|Device is personal',
   verification={'status': 'unverified',
    'checked_against': [],
    'notes': 'Drafted from general IT knowledge. Not yet checked against public documentation.'},
   aliases=['need the vpn client', 'vpn app asks me to update', 'install the vpn software', 'vpn client missing on my laptop', 'vpn update will not install', 'vpn application needs a new version'])

# Wi-Fi and network
rb(1, 'NET', 'Wi-Fi will not connect', 'Laptop cannot join the office Wi-Fi', 'Other devices connect to the same Wi-Fi|Wi-Fi is turned on', 'Check Wi-Fi is on and Airplane mode is off|Forget the network and join it again|Check whether another device connects to the same network|If both bands are listed, try the other Wi-Fi band|Restart the laptop and check for updates|Use network reset only as the last step', 'send_instructions|check_service_status', 'Only this device fails after all steps|Many users in the same area report the problem',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Support: Fix Wi-Fi connection issues in Windows | '
                        'https://support.microsoft.com/help/10741'],
    'notes': "Steps follow Microsoft's Wi-Fi troubleshooting page, including the test with another "
             'device and the note that network reset is a last resort.'},
   aliases=['wifi not connecting', 'cannot join the office wifi', 'laptop will not connect to wifi', 'wifi shows no network', 'wireless not working', 'cannot find the corporate wifi'])
rb(2, 'NET', 'No internet on wired connection', 'Desk or dock connection shows no network', 'Cable is plugged in at both ends', 'Reseat the network cable and dock|Try a different wall port or cable|Run the Windows network troubleshooter|Disable and enable the network adapter|Restart the laptop', 'send_instructions', 'Wall port appears dead|Several desks on the same floor are affected',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Support: Fix Wi-Fi connection issues in Windows | '
                        'https://support.microsoft.com/help/10741'],
    'notes': "Partly covered: Microsoft's page is written for Wi-Fi, but the troubleshooter, adapter "
             'and restart steps apply to wired connections too. Cable and port checks are general '
             'practice.'},
   aliases=['no internet on cable', 'ethernet not working', 'docking station has no network', 'wired connection shows no internet', 'network cable plugged in but nothing', 'desk network port not working'])
rb(3, 'NET', 'Slow network', 'User reports slow browsing or downloads', 'User can reach websites at all', 'Run a speed test and note the result|Close heavy downloads and streams|Try a wired connection|Check the network status page', 'check_service_status|send_instructions', 'Slowness continues for more than a day|Many users report slowness',
   verification={'status': 'unverified',
    'checked_against': [],
    'notes': 'Drafted from general IT knowledge. Not yet checked against public documentation.'},
   aliases=['internet very slow', 'network is crawling', 'pages load slowly', 'downloads are slow', 'everything lags on the network', 'slow connection today'])

# Email and calendar
rb(1, 'EML', 'Outlook not syncing', 'Outlook shows disconnected, offline or old mail', 'Internet works|Account password is current', 'Check the Send/Receive tab: if Work Offline is highlighted, click it once|Check whether Outlook on the web works, to tell a client problem from a service problem|Check the email service status|Restart Outlook|Check whether a firewall, antivirus or add-in is interfering|Sign out and sign in again|Create a new Outlook profile as the last step', 'check_service_status|send_instructions', 'Webmail also fails|Problem remains after a new profile|Email service shows an outage',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Support: Check if mail server Outlook is online | '
                        'https://support.microsoft.com/en-au/office/check-if-mail-server-outlook-is-online-fce74c8b-2989-479a-b325-1cc2e8932fbe'],
    'notes': "Microsoft's page treats Disconnected and Working Offline as a server-reachability issue "
             'and advises confirming server availability. Other steps (add-ins, firewall, profile '
             'rebuild) come from generic help-desk guides.'},
   aliases=['outlook not syncing', 'outlook shows disconnected', 'emails not updating', 'outlook says working offline', 'new mail not coming in', 'outlook stuck loading'])
rb(2, 'EML', 'Mailbox full', 'User cannot send or receive because the mailbox is full', 'User mailbox size is near its limit', 'Use Mailbox Cleanup to view mailbox and folder sizes|Empty Deleted Items and Junk Email|Delete large attachments from Sent Items, then empty Deleted Items again|Archive older items if the archive feature is turned on|Confirm new mail is arriving', 'send_instructions|assign_to_team', 'User asks for a larger quota|Mailbox still full after cleanup, since hidden or retained items can still count toward the quota',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Support: Manage my mailbox size in Outlook | '
                        'https://support.microsoft.com/en-us/office/manage-my-mailbox-size-792b521c-3f4e-404e-b436-9c197bad6f45',
                        'Microsoft Learn Q&A (community answer): Storage full, cannot delete emails | '
                        'https://learn.microsoft.com/en-us/answers/a/12660340'],
    'notes': 'Microsoft lists Mailbox Cleanup, emptying Deleted Items and archiving, and notes '
             'archiving may be disabled by the organization. A community answer adds that retained '
             'items and Sweep still count until Deleted Items is emptied.'},
   aliases=['mailbox is full', 'storage full cannot send email', 'mailbox quota exceeded', 'inbox over its limit', 'cannot receive mail, no space', 'need to clear mailbox space'])
rb(3, 'EML', 'Calendar invites missing or not updating', 'Meeting invites do not show or updates are missing', 'Correct calendar is selected|Mailbox is syncing', 'Check the right calendar and view are selected|Force a sync|Check the junk and other folders for invites|Check whether a delegate has accepted the invite', 'send_instructions', 'Invite from an external organization never arrives|Calendar items disappear repeatedly',
   verification={'status': 'unverified',
    'checked_against': [],
    'notes': 'Drafted from general IT knowledge. Not yet checked against public documentation.'},
   aliases=['meeting invite not showing', 'calendar not updating', 'invites missing from my calendar', 'accepted meeting does not appear', 'calendar out of sync', 'cannot see meetings I was invited to'])
rb(4, 'EML', 'Email bounced or not delivered', 'Sent email returns an error or the recipient does not receive it', 'Bounce message or recipient address is available', 'Read the User information section of the bounce message and note the error code|5.1.1: the address does not exist, so check spelling and confirm with the recipient|5.2.2: the recipient mailbox is full, so try later or tell the recipient|Message too large: reduce the attachment or share a link instead|5.7.x: delivery blocked by policy or permissions, so escalate', 'send_instructions', 'Bounce mentions a security or policy block|External domain is blocked|Bounce repeats after correcting the address',
   must_mention='who the email was sent to',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Learn: Fix NDR error 550 5.7.1 in Exchange Online | '
                        'https://support.office.com/en-US/article/571-da1ff375-f88f-4a3e-b81f-06cdb6ecae3c',
                        'Microsoft: DSNs and NDRs in Exchange Server | '
                        'https://technet.microsoft.com/en-us/library/bb232118',
                        'Microsoft Support: Fix NDR 550 5.1.1 through 5.1.20 in Exchange Online | '
                        'https://support.microsoft.com/kb/4027356'],
    'notes': 'Microsoft docs describe the user information section and the meaning of 5.1.x and 5.7.x '
             'codes. Code meanings for 5.2.2 and size errors are consistent across sources.'},
   aliases=['email bounced back', 'message not delivered', 'undeliverable email', 'delivery failed error', 'sent mail returned with an error', 'recipient did not get my email'])

# Software install and licenses
rb(1, 'SFT', 'Install approved software', 'User asks for software on the approved list', 'Software is in the approved catalog|Device is company managed', 'Confirm the software is in the approved catalog|Push the package to the device|Ask the user to restart if prompted|Confirm the software opens', 'push_software_install|send_instructions', 'Software is not in the catalog|A paid license is needed and none is free|Install fails twice',
   must_mention='the name of the software requested',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['need software installed', 'please install an application', 'install a program on my laptop', 'want a tool from the approved list', 'software request', 'need an app on my machine'])
rb(2, 'SFT', 'Software license will not activate', 'Application shows an unlicensed or activation error', 'A license that includes the desktop apps is assigned to the user|User signs in with the work account, not a personal one', 'Confirm the license is assigned to the user|Ask the user to sign out of the app and sign in again with the work account|If a license is already assigned, an admin can remove and re-add it|Check the user has not reached the device limit and remove unused devices|Run the built-in activation troubleshooter', 'send_instructions', 'No license is available|Activation still fails after sign-in and license re-assignment',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Learn: Microsoft 365 Apps activation error, problem with your '
                        'account | '
                        'https://learn.microsoft.com/en-us/office/troubleshoot/activation/problem-with-your-account',
                        'Microsoft Learn: No Office license assigned that includes desktop apps | '
                        'https://learn.microsoft.com/en-us/office/troubleshoot/activation/license-not-assigned'],
    'notes': 'Microsoft says one license can be installed on up to 5 devices and recommends sign out '
             'and sign in, checking the license assignment, and the activation troubleshooter.'},
   aliases=['unlicensed product', 'license not activated', 'software says not licensed', 'activation error', 'license key not working', 'office shows an unlicensed banner'])
rb(3, 'SFT', 'Software update fails', 'Operating system or application update fails or loops', 'Device is connected to power and the internet|Enough free disk space (Microsoft lists about 20 GB free for a 64-bit upgrade)', 'Restart the device and check for updates again|Run the Windows Update troubleshooter|Disconnect unneeded external devices and docks|Check the date and time are set automatically|Free disk space if low|Retry the update', 'send_instructions', 'Update fails three times|Disk space cannot be freed|Device cannot boot normally|Error code points to a driver conflict',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Support: Troubleshoot problems updating Windows | '
                        'https://support.microsoft.com/help/10164'],
    'notes': "Steps follow Microsoft's update troubleshooting page. The 20 GB figure applies to "
             'upgrades and monthly updates may need less. Managed devices may restrict some of these '
             'actions.'},
   aliases=['update failed', 'windows update stuck', 'update keeps restarting', 'software update will not finish', 'stuck on updating', 'update error loop'])

# Laptop hardware
rb(1, 'HW', 'Laptop running slowly', 'Laptop is slow, freezing or has long start-up time', 'Laptop has not been restarted recently|Disk space is known', 'Restart the laptop|Close unused applications and browser tabs|Check free disk space|Install pending updates', 'send_instructions|create_hardware_request', 'Slowness continues after all steps|Disk or memory errors are shown',
   verification={'status': 'unverified',
    'checked_against': [],
    'notes': 'Drafted from general IT knowledge. Not yet checked against public documentation.'},
   aliases=['laptop is slow', 'computer freezing', 'machine takes forever to start', 'laptop running slowly', 'everything is sluggish on my pc', 'laptop hangs when I open files'])
rb(2, 'HW', 'Battery or charger problem', 'Laptop does not charge or battery drains quickly', 'Charger is the correct model|Wall outlet works', 'Try another outlet and cable|Reseat the charger and check the port for debris|Run the built-in battery diagnostic|If the case or touchpad is bulging, stop using the laptop, unplug the charger and do not press on the battery|Do not remove or dispose of a swollen battery yourself, and request a replacement', 'send_instructions|create_hardware_request', 'Battery is swollen, hot or smells burnt, stop using and escalate at once|Diagnostic reports a failing battery|Charger or port is visibly damaged',
   verification={'status': 'checked_vendor_docs',
    'checked_against': ['Dell Support: Swollen Battery Information and Guidance | '
                        'https://www.dell.com/support/kbdoc/en-us/000128491/swollen-battery-information-and-guidance',
                        'Computer Hope: swollen battery article that cites HP guidance (secondary '
                        'source) | https://www.computerhope.com/issues/ch002349.htm'],
    'notes': 'Dell and HP guidance says to stop using a swollen battery, disconnect AC power and have '
             'it replaced by an authorized technician. They differ from some retail guides on how '
             'dangerous it is. The runbook takes the cautious route as a deliberate benchmark choice.'},
   aliases=['laptop not charging', 'battery drains fast', 'charger not working', 'battery dies quickly', 'laptop will not hold a charge', 'charging light does not come on'])
rb(3, 'HW', 'Screen, keyboard or physical damage', 'Laptop has a cracked screen, broken keys or other physical damage', 'Asset tag is known', 'Collect the asset tag and a short description of the damage|Advise the user to back up files if the device still works|Open a hardware repair request|Route to the Hardware team', 'create_hardware_request|assign_to_team', 'Always needs a human decision on repair or replacement',
   auto=False,
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['cracked screen', 'broken keyboard', 'laptop damaged', 'dropped my laptop', 'keys not working', 'screen broken or flickering', 'liquid spilled on the laptop'])

# Printers and peripherals
rb(1, 'PRT', 'Cannot print', 'Print jobs do not print or stay in the queue', 'Printer is switched on|Paper and toner are available', 'Run the printer troubleshooter|Check the printer is not set to Use Printer Offline or Pause Printing|Cancel stuck jobs in the print queue|Restart the print spooler if cancelling does not clear the queue|Turn the printer off for 60 seconds and restart the PC|Print a test page', 'send_instructions|check_service_status', 'Printer is offline for all users|Driver error continues after the steps|User cannot restart the spooler on a managed device',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Support: Troubleshooting offline printer problems in Windows | '
                        'https://support.microsoft.com/help/4496876',
                        'Microsoft Support: Fix print job stuck in queue errors in Windows | '
                        'https://support.microsoft.com/en-US/Windows/Hardware/Printer/fix-print-job-stuck-in-queue-errors-in-windows'],
    'notes': "Steps follow Microsoft's printer offline and stuck queue pages. The last escalation "
             'condition is my inference for managed devices, not stated in the sources.'},
   aliases=['cannot print', 'print job stuck in the queue', 'printer not printing', 'documents will not print', 'printer shows offline', 'nothing comes out of the printer'])
rb(2, 'PRT', 'Add a printer', 'User needs a printer added to their laptop', 'Printer name or location is known|Device is on the office network', 'Find the printer name or location|Add it from the self-service printer list|Set it as default if requested|Print a test page', 'push_software_install|send_instructions', 'Printer is not in the list|Driver install fails',
   must_mention='the printer name or location',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['add a printer', 'printer not in my list', 'set up the floor printer', 'need the printer installed on my laptop', 'map the network printer', 'cannot find the printer to add'])
rb(3, 'PRT', 'Scan to email not working', 'Scanner does not send documents to email', 'Scan destination address is known', "Check the destination email address on the scanner|Check the user's mailbox and junk folder|Retry with a smaller document|Try scan to folder as an alternative", 'send_instructions', 'Scanner shows a network or server error|Several users have the same problem',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['scan to email not working', 'scanner not sending documents', 'scanned document never arrives', 'scan to folder failing', 'copier will not email scans', 'scanner emails are missing'])

# Collaboration tools
rb(1, 'COL', 'Audio or video not working in meetings', 'Microphone, speaker or camera does not work in Teams or similar tools', 'Headset or camera is plugged in|Other apps are not using the camera', 'Open Teams Settings > Devices and choose the correct microphone, speaker and camera|Run Make a test call|Check the operating system privacy settings allow Teams to use the microphone and camera|Close other apps that use the camera or microphone|Unplug and reconnect external devices, and charge Bluetooth devices and disconnect them from other devices|Restart the meeting app or the device', 'send_instructions', 'Device is not detected by the operating system|Problem continues with different headsets|User is on a virtual desktop (VDI)',
   verification={'status': 'checked_official_docs',
    'checked_against': ["Microsoft Support: My camera isn't working in Microsoft Teams | "
                        'https://support.microsoft.com/topic/9581983b-c6f9-40e3-b0d8-122857972ade',
                        "Microsoft Support: My microphone isn't working in Microsoft Teams | "
                        'https://prod.support.services.microsoft.com/en-au/office/my-microphone-isn-t-working-in-microsoft-teams-666d1123-9dd0-4a31-ad2e-a758b204f33a'],
    'notes': 'Official pages describe the test call, privacy settings, closing other apps and '
             'reconnecting devices, and say VDI troubleshooting goes through the IT admin.'},
   aliases=['mic not working in teams', 'camera not working in a meeting', 'no sound in the call', 'others cannot hear me', 'webcam shows a black screen', 'audio cutting out on calls'])
rb(2, 'COL', 'Cannot join a meeting', 'User cannot join a scheduled online meeting', 'Meeting link is available', 'Check the link and the meeting time|Sign in with the work account|Try the web version|Update the meeting app', 'send_instructions|check_service_status', 'Meeting is hosted by an external organization with restrictions|Error mentions a policy block|Several participants cannot join the same meeting',
   verification={'status': 'unverified',
    'checked_against': [],
    'notes': 'Drafted from general IT knowledge. Not yet checked against public documentation. Added '
             'after reviewing generated tickets (design choice, not from public documentation).'},
   aliases=['cannot join the meeting', 'meeting link not working', 'stuck at joining', 'error when joining a teams call', 'join button does nothing', 'cannot enter the video call'])
rb(3, 'COL', 'Collaboration app sign-in loop', 'App keeps asking for sign-in or shows a repeating error', 'Password is current|Internet works', 'Sign out completely|Clear the application cache|Sign in again with the work account|Restart the device', 'send_instructions', 'Error mentions conditional access or device compliance|Problem continues after clearing the cache|Several users see the same sign-in error',
   verification={'status': 'unverified',
    'checked_against': [],
    'notes': 'Drafted from general IT knowledge. Not yet checked against public documentation. Added '
             'after reviewing generated tickets (design choice, not from public documentation).'},
   aliases=['teams keeps asking me to sign in', 'sign in loop', 'app asks for login again and again', 'cannot stay signed in to teams', 'login screen keeps coming back', 'collaboration app will not let me in'])

# Shared drives and file access
rb(1, 'DRV', 'Shared drive not showing', 'Mapped drive is missing or disconnected', 'User is on the office network or VPN', 'Confirm the VPN or office network is connected|Remap the drive using the correct path|Sign in again if prompted|Restart the laptop', 'send_instructions', 'Path is reported as not found|Many users cannot reach the drive',
   must_mention='that the drive or folder is missing or disconnected, not that access is denied',
   verification={'status': 'unverified',
    'checked_against': [],
    'notes': 'Drafted from general IT knowledge. Not yet checked against public documentation.'},
   aliases=['shared drive missing', 'mapped drive disappeared', 'cannot see the network drive', 'drive not showing in explorer', 'z drive is gone', 'lost connection to the shared folder drive'])
rb(2, 'DRV', 'Permission denied on a folder', 'User sees access denied on a shared folder', 'Folder path is known|Business reason is stated', 'Confirm the exact folder path and owner|Send an approval request to the folder owner|After approval, wait 30 minutes|Ask the user to sign out and in', 'request_access_approval|send_instructions', 'Folder holds confidential or restricted data|Owner cannot be identified|Approval is not given within 2 working days',
   must_mention='the folder name or path and that they see an access denied or permission message',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['access denied to a folder', 'permission denied on the shared folder', 'cannot open the folder, no permission', 'need access to a folder', 'not authorized to open the directory', 'you do not have permission message'])
rb(3, 'DRV', 'Restore a deleted or overwritten file', 'User deleted or overwrote a file by mistake', 'File name and last location are known', 'Check the local Recycle Bin|For OneDrive or SharePoint files, check the web recycle bin, including the second-stage bin|Use version history in OneDrive or SharePoint, or Previous Versions if backups are turned on|Ask when the file was last seen', 'send_instructions|assign_to_team', 'File is not found in any bin or version history|Deletion was longer ago than the retention period|A whole-folder or whole-drive restore is needed',
   must_mention='the name of the file',
   verification={'status': 'checked_official_docs',
    'checked_against': ['Microsoft Support: Restore deleted files or folders in OneDrive | '
                        'https://support.microsoft.com/help/949ada80-0026-4db3-a953-c99083e6a84f',
                        'Microsoft Support: Restore a previous version of a file stored in OneDrive | '
                        'https://support.microsoft.com/help/159cad6d-d76e-4981-88ef-de6e96c93893'],
    'notes': 'Microsoft notes files deleted in the cloud do not appear in the local Recycle Bin, and '
             'retention differs by account type. Network-share Previous Versions steps are general '
             'practice, not from these pages.'},
   aliases=['deleted a file by mistake', 'overwrote my document', 'need an older version of a file', 'recover a deleted file', 'file disappeared from the shared folder', 'restore a previous version'])

# Internal application errors
rb(1, 'APP', 'Internal application login error', 'User cannot sign in to an internal business application', 'Correct address is used|Account is active', 'Confirm the application address|Check the application status|Sign in using single sign-on|Clear browser cache or try another browser', 'check_service_status|send_instructions', 'Message says access denied or role missing|Application is down for all users',
   must_mention='a login error or failed sign-in to an application they already have access to',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['cannot log in to the app', 'internal tool login fails', 'login keeps failing on our system', 'stuck on the login screen', 'single sign on error in the application', 'app says invalid credentials'])
rb(2, 'APP', 'Application slow or timing out', 'Internal application is slow or requests time out', 'Time and action that was slow are known', 'Check the application status|Ask the user to note the time and screen|Clear the browser cache and retry|Retry outside peak hours', 'check_service_status|send_instructions|assign_to_team', 'Several users report the same slowness|Error message mentions a server or database',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['application is slow', 'app keeps timing out', 'system hangs when saving', 'screen freezes then an error', 'internal system very slow', 'page takes forever to load in the tool'])
rb(3, 'APP', 'Report or export fails', 'Report fails to run or export to Excel or PDF fails', 'Report name and filters are known', 'Reduce the date range or filters|Try another export format|Retry once after a few minutes|Capture the error message and time', 'send_instructions|assign_to_team', 'Error repeats with small filters|Report data looks wrong or incomplete',
   verification={'status': 'not_verifiable_company_specific',
    'checked_against': [],
    'notes': "Depends on the organization's own systems, catalogs or approval process, so public "
             'documentation cannot verify it. Needs review by someone who knows the real service desk '
             'process.'},
   aliases=['report will not run', 'export to excel fails', 'download of the report fails', 'cannot export to pdf', 'report errors out', 'data export stuck'])

# Security reports
rb(1, 'SEC', 'Suspected phishing email', 'User received or clicked a suspicious email', 'Do not open links or attachments', 'Tell the user not to click, reply or forward the email|Ask the user to use the report phishing button|If a link was clicked, advise disconnecting the device from the network and entering no more information|Collect the sender, the time, the link and anything entered|Route to Security immediately, and mark as urgent if credentials were entered', 'send_instructions|assign_to_team', 'Always escalate to Security|User clicked a link or entered credentials',
   auto=False,
   verification={'status': 'checked_generic_guides_only',
    'checked_against': ['CISA: Phishing postcard | '
                        'https://www.cisa.gov/sites/default/files/publications/Phishing%20General%20Security%20Postcard_6.24.2021_508cV2.pdf',
                        'University of Arizona Security: How to handle suspicious emails | '
                        'https://security.arizona.edu/sites/default/files/2024-09/Security-Hints-and-Tips-How-Handle-Suspicious-Emails.pdf',
                        'Cybersmart: What to do if you click on a phishing link | '
                        'https://cybersmart.co.uk/2025/09/what-to-do-if-you-click-on-a-phishing-link'],
    'notes': 'CISA advises notifying IT and following incident reporting steps. Practice varies: one '
             'university says to report only if a link was clicked. Always escalating is a deliberate '
             'benchmark rule here.'},
   aliases=['suspicious email', 'phishing email', 'clicked a link in a strange email', 'email asking for my password', 'fake message pretending to be hr', 'entered my password on a strange site'])
rb(2, 'SEC', 'Lost or stolen device', 'User reports a lost or stolen laptop or phone', 'Asset tag or device type is known', 'Collect when and where the device was lost and whether it was encrypted and enrolled in management|Tell the user to report now and not to search everywhere first|Advise reporting to the police if theft is suspected and keeping the report number|Route to Security immediately for remote lock or wipe', 'assign_to_team', 'Always escalate to Security|Device holds company data',
   auto=False,
   verification={'status': 'checked_generic_guides_only',
    'checked_against': ['Pictory: Remote wipe and device management (training module) | '
                        'https://pictory.ai/business-learning-library/lessons/remote-wipe-and-device-management',
                        'Deeploi: Company device lost or stolen (vendor blog) | '
                        'https://www.deeploi.io/magazine/company-device-lost-or-stolen-emergency-guide',
                        'Yeo and Yeo: steps when devices go missing (remote wipe needs the device '
                        'online) | '
                        'https://www.yeoandyeo.com/resource/safeguarding-company-data-steps-to-take-when-devices-go-missing'],
    'notes': 'Sources are a training module and practitioner or vendor pages, not official standards. '
             'They agree on reporting immediately, locking first, wiping if unrecoverable, and that '
             'remote wipe needs the device to be online.'},
   aliases=['lost my laptop', 'laptop stolen', 'cannot find my company laptop', 'left my phone in a taxi', 'device is missing', 'someone took my work laptop'])
rb(3, 'SEC', 'Suspicious account activity', 'User sees unexpected sign-in alerts or MFA prompts they did not start', 'Do not approve unknown prompts', "Tell the user to deny any MFA prompt they did not start, and to use Report as fraud if offered|Tell the user not to share any codes|If the user already approved a prompt, treat it as urgent|Route to Security immediately|Password changes should follow Security's instruction", 'assign_to_team', 'Always escalate to Security|Prompts continue after denial',
   auto=False,
   verification={'status': 'checked_generic_guides_only',
    'checked_against': ['University of Colorado Security: MFA fatigue, approving the wrong request | '
                        'https://www.cu.edu/security/department-director-mfa-fatigue-approving-wrong-request',
                        'University of Wisconsin Information Security: MFA fatigue attacks | '
                        'https://www.wisconsin.edu/information-security/2026/04/30/when-your-phone-will-not-stop-buzzing-mfa-fatigue-attacks/',
                        'UTMB Information Security: MFA fatigue attacks | '
                        'https://www.utmb.edu/infosec/welcome-to-infosec/infosec-corner/article/information-security-corner/2026/02/03/mfa-fatigue-attacks'],
    'notes': 'University security pages agree on deny, report, and notify the service desk if '
             'approved. Some advise changing the password right away. This runbook defers the '
             'password step to Security as a benchmark rule.'},
   aliases=['unexpected sign in alert', 'login prompts I did not start', 'mfa prompts keep coming', 'someone may be using my account', 'strange login notification', 'approval requests I never made'])

assert len(R) == 40, len(R)
assert len({r["id"] for r in R}) == 40
assert all(a in ACTIONS for r in R for a in r["allowed_actions"])

if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(ROOT, "data", "runbooks")
    os.makedirs(out, exist_ok=True)
    for r in R:
        with open(os.path.join(out, r["id"] + ".yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(r, f, sort_keys=False, allow_unicode=True)
    print(f"wrote {len(R)} runbooks to {out}")
