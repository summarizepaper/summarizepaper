"""Watch the web process: its threads and its database pool, logged every few minutes, and a restart when stuck.

The web dyno used to block once a day: worker threads kept database
connections they never gave back (see sources.in_thread), the pool ran dry,
every request then waited for a connection while holding a thread, and the
process ran out of threads ("can't start new thread"); it served 500s until
the next restart. Each log line groups the threads by where they wait and
gives the pool's use. When the process stays stuck (too many threads, or a
pool with requests waiting and no free connection) for STUCK_MINUTES, it
alerts Sentry and stops itself: Heroku starts a fresh one in seconds.

The process also grows and never gives memory back: from 237 MB at start to
845 MB (351 MB of it swapped) after 8 hours of scrapers on 3 November, past
the dyno's 512 MB quota, where every request slows down and Heroku logs R14.
Past MEMORY_LIMIT_MB (memory plus swap) for STUCK_MINUTES, it restarts too.

The limit is lower than the quota because the process sees less than Heroku
does: Heroku's memory_total counts the dyno's whole cgroup (swap cache, kernel
memory), which a dyno cannot read (only memory.limit_in_bytes is exposed). On
4 December the process counted 504 MB while Heroku logged 730 MB and R14 for
hours: a limit of 600 never fired. At 450 it fired four times in 14 hours on
5 December, once 36 minutes after a start: the process starts near 370 MB and
a few heavy requests add 80 MB it keeps (its Python objects grew only 10%, its
sockets not at all), so the limit is 520, and a process older than
NIGHTLY_AFTER_HOURS restarts at NIGHTLY_HOUR (Paris), when few people use the
site, which clears the swap the dyno gathers before it slows the day.

Postgres (essential-1) allows 20 connections for all dynos together, and on
3 December they ran out for 45 minutes (280 "too many connections" in Sentry)
with no trace of who held them. Every connection now carries its dyno's name
(application_name, see settings), each check counts them in pg_stat_activity
by dyno and state, the log line gives the count, and past DB_ALERT
connections, or when none is left to count with, Sentry gets the breakdown.
"""
import collections
import datetime
import gc
import logging
import os
import signal
import sys
import threading
import time
import traceback
from zoneinfo import ZoneInfo

from django.db import connections

logger = logging.getLogger(__name__)

CHECK = 60  # seconds
REPORT_EVERY = 5  # checks: a log line every 5 minutes
ALERT = 150  # threads; about 20 normally
STUCK_THREADS = 200
STUCK_MINUTES = 3  # a stuck process serves only errors: restart it soon
MEMORY_LIMIT_MB = 520  # this process's memory plus swap, which Heroku counts higher (see above); quota 512, killed at 1024
NIGHTLY_AFTER_HOURS = 12
NIGHTLY_HOUR = 4  # Paris time
STARTED = time.monotonic()
DB_LIMIT = 20  # essential-1, all dynos together
DB_ALERT = 16
DB_ALERT_EVERY = 10  # checks: at most one Sentry alert every 10 minutes


def where(frame):
    """Where a thread waits: its innermost frame, and the innermost frame of our own code when there is one."""
    stack = traceback.extract_stack(frame)
    ours = [f for f in stack if '/summarizer/' in f.filename or '/arxivsummarizer/' in f.filename]
    places = [stack[-1]] + ([ours[-1]] if ours and ours[-1] is not stack[-1] else [])
    return ' < '.join('%s:%s %s' % (f.filename.rsplit('/', 2)[-1], f.lineno, f.name) for f in places)


def pool_stats():
    """(connections in use, pool size, max size, requests waiting), or None without a pool (tests, sqlite)."""
    pool = getattr(connections['default'], 'pool', None)
    if pool is None:
        return None
    stats = pool.get_stats()
    size = stats.get('pool_size', 0)
    return size - stats.get('pool_available', 0), size, pool.max_size, stats.get('requests_waiting', 0)


def db_sessions():
    """(connections, text) of the database's connections by dyno and state, the oldest idle age with each, e.g.
    (7, 'web.1 5 (active 2, idle 3, idle for 1800 s); run.4321 2 (active 2)'); (None, why) when they cannot be
    read, DB_LIMIT when it is for want of a connection; (None, '') off Postgres (tests)."""
    from django.db import OperationalError, connection
    if connection.vendor != 'postgresql':
        return None, ''
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT coalesce(nullif(application_name, ''), '?'), coalesce(state, '?'), count(*), "
                           "max(extract(epoch FROM now() - state_change)) FROM pg_stat_activity "
                           "WHERE datname = current_database() AND pid <> pg_backend_pid() GROUP BY 1, 2")
            rows = cursor.fetchall()
    except OperationalError as error:
        full = 'too many connections' in str(error)
        return (DB_LIMIT if full else None), 'unread: %s' % ('all taken' if full else str(error).splitlines()[0][:120])
    finally:
        connection.close()  # this thread's own, opened once a minute
    by_dyno = collections.defaultdict(list)
    for name, state, count, age in rows:
        by_dyno[name].append((state, count, age))
    total = sum(count for _n, _s, count, _a in rows) + 1  # + the one counting
    parts = []
    for name, states in sorted(by_dyno.items(), key=lambda item: -sum(c for _s, c, _a in item[1])):
        idle = max((age or 0 for state, _c, age in states if state == 'idle'), default=0)
        parts.append('%s %d (%s%s)' % (name, sum(c for _s, c, _a in states),
                                         ', '.join('%s %d' % (state, c) for state, c, _a in sorted(states)),
                                         ', idle for %d s' % idle if idle else ''))
    return total, '; '.join(parts)


def report(level=logging.WARNING, note='', db=''):
    frames = sys._current_frames()
    counts = collections.Counter(where(frames[t.ident]) for t in threading.enumerate() if t.ident in frames)
    pool = pool_stats()
    logger.log(level, 'threadwatch: %d threads; %s MB (%s swapped; %s); pool %s; db %s%s; %s', threading.active_count(),
               memory_mb(), memory_mb(('VmSwap',)), memory_parts(),
               '%d/%d in use (max %d), %d waiting' % pool if pool else 'none', db or '-', note,
               '; '.join('%d x %s' % (n, place) for place, n in counts.most_common(8)))


def memory_mb(names=('VmRSS', 'VmSwap')):
    """Resident plus swapped memory of this process in MB (less than Heroku's memory_total), or None off Linux."""
    try:
        with open('/proc/self/status') as status:
            fields = dict(line.split(':', 1) for line in status if ':' in line)
    except OSError:
        return None
    return sum(int(fields.get(name, '0 kB').split()[0]) for name in names) // 1024


def memory_parts():
    """Where the process's memory is, to follow what grows over hours (Heroku's memory_total gains about 200 MB
    more than VmRSS + VmSwap after 15 hours): anonymous, file-backed and shared resident MB, open files and
    sockets, and the objects Python's collector tracks."""
    parts = ['%s %s' % (label, memory_mb((name,))) for label, name in
             (('anon', 'RssAnon'), ('file', 'RssFile'), ('shmem', 'RssShmem'))]
    links = []
    try:
        fds = os.listdir('/proc/self/fd')
    except OSError:
        fds = []
    for fd in fds:
        try:
            links.append(os.readlink('/proc/self/fd/%s' % fd))
        except OSError:
            pass  # closed since the listing (the listing's own descriptor, for one)
    sockets = sum(link.startswith('socket:') for link in links)
    return '; '.join(parts + ['%d fds (%d sockets)' % (len(links), sockets), '%d objects' % len(gc.get_objects())])


def stuck():
    """True when the process cannot serve: too many threads, too much memory, or requests waiting for a pool with no
    free connection."""
    if threading.active_count() >= STUCK_THREADS:
        return True
    memory = memory_mb()
    if memory and memory >= MEMORY_LIMIT_MB:
        return True
    pool = pool_stats()
    return bool(pool) and pool[0] >= pool[2] and pool[3] > 0


def restart():
    """Stop the process: daphne exits on SIGTERM, and Heroku starts a new dyno process."""
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(30)
    os._exit(1)  # SIGTERM did not end it


def paris_hour():
    return datetime.datetime.now(ZoneInfo('Europe/Paris')).hour


def nightly_due():
    """True when the process is older than NIGHTLY_AFTER_HOURS and it is NIGHTLY_HOUR in Paris."""
    return time.monotonic() - STARTED >= NIGHTLY_AFTER_HOURS * 3600 and paris_hour() == NIGHTLY_HOUR


def tick(state):
    """One check; state is {'checks', 'stuck_for'}, kept between checks."""
    state['checks'] += 1
    state['stuck_for'] = state['stuck_for'] + 1 if stuck() else 0
    used, db = db_sessions()
    db = '%s/%d: %s' % (used, DB_LIMIT, db) if used else db
    if state['stuck_for'] * CHECK >= STUCK_MINUTES * 60:
        report(logging.ERROR, ', stuck for %d minutes: restarting' % STUCK_MINUTES, db)  # Sentry
        restart()
    elif nightly_due():
        report(logging.WARNING, ', up %d hours: nightly restart' % ((time.monotonic() - STARTED) // 3600), db)
        restart()
    elif threading.active_count() >= ALERT:
        report(logging.ERROR, ', the web process is piling threads up', db)  # Sentry
    elif used and used >= DB_ALERT and state.get('db_alert', -DB_ALERT_EVERY) <= state['checks'] - DB_ALERT_EVERY:
        state['db_alert'] = state['checks']
        report(logging.ERROR, ', database connections nearly all taken', db)  # Sentry, with who holds them
    elif state['checks'] % REPORT_EVERY == 0:
        report(db=db)


def loop():
    state = {'checks': 0, 'stuck_for': 0}
    while True:
        time.sleep(CHECK)
        try:
            tick(state)
        except Exception:
            logger.exception('threadwatch failed')


def start():
    threading.Thread(target=loop, name='threadwatch', daemon=True).start()
