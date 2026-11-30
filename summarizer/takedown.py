"""Papers taken off the site at their authors' request.

An id listed in REMOVED (arXiv form, without version) is answered 410 Gone at every address that names it (the
paper page in every language, its preview image, chat, audio, exports, the /abs/ redirect: Middleware), the
summary pipeline refuses it (the page's websocket and the digest's summarize_now), so no visit writes it again,
and `manage.py takedown` deletes what the site kept of it. Users' own rows (their reading history, collections,
chats) stay theirs; the links in them lead to the 410.

Listed requests:
- 2311.18453: request of its main author, 2026-11-30; withdrawn from arXiv (v2, 2026-03-05).
"""
import re

from django.http import HttpResponse

REMOVED = {
    '2311.18453',
}

_ID = re.compile(r'(?<![\w.])(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?(?:/|--)\d{7})(?:v\d+)?(?!\w|\.\d)')

MESSAGE = ('This paper was removed from this site at the request of its authors. '
           'Cet article a été retiré de ce site à la demande de ses auteurs.')


def base(arxiv_id):
    """The arXiv id without version, in arXiv form ('hep-th--9901001v2' -> 'hep-th/9901001')."""
    return re.sub(r'v\d+$', '', (arxiv_id or '').strip()).replace('--', '/')


def removed(arxiv_id):
    return base(arxiv_id) in REMOVED


def names_removed(text):
    """Whether a path or text names a removed paper."""
    return any(base(m.group(0)) in REMOVED for m in _ID.finditer(text or ''))


def gone():
    response = HttpResponse(MESSAGE, status=410, content_type='text/plain; charset=utf-8')
    response['X-Robots-Tag'] = 'noindex'
    response['Cache-Control'] = 'no-store'
    return response


class Middleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if REMOVED and names_removed(request.path):
            return gone()
        return self.get_response(request)
