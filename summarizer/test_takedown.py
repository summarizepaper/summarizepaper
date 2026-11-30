from io import StringIO
from unittest import mock

from asgiref.sync import async_to_sync
from channels.testing import WebsocketCommunicator
from django.contrib.auth.models import User
from django.core.cache import cache
from django.core.management import call_command
from django.test import TestCase, TransactionTestCase, override_settings

from . import takedown
from .models import ArxivPaper, Generated, PaperText, PaperVisit, RemovedPaper, SummaryPaper


class TakedownTests(TestCase):
    def setUp(self):
        cache.clear()
        self.addCleanup(takedown.forget)  # the rollback sends no post_delete
        RemovedPaper.objects.all().delete()
        RemovedPaper.objects.create(arxiv_id='2311.18453')
        RemovedPaper.objects.create(arxiv_id='hep-th/9901001')

    def test_ids_with_and_without_version(self):
        for aid in ('2311.18453', '2311.18453v1', '2311.18453v12', 'hep-th--9901001v2', 'hep-th/9901001',
                    'arXiv:2311.18453v1', 'arxiv_2311.18453v1'):
            self.assertTrue(takedown.removed(aid), aid)
        for aid in ('2311.18454v1', '2311.184530v1', '12311.18453', '', None):
            self.assertFalse(takedown.removed(aid), aid)

    def test_the_list_follows_the_table(self):
        self.assertFalse(takedown.removed('2101.00001'))
        row = RemovedPaper.objects.create(arxiv_id='2101.00001')
        self.assertTrue(takedown.removed('2101.00001v3'))
        row.delete()
        self.assertFalse(takedown.removed('2101.00001v3'))

    def test_every_address_naming_it_is_gone(self):
        for path in ('/en/paper/2311.18453v1/', '/fr/paper/2311.18453/', '/paper/2311.18453v2/',
                     '/og/en/p/2311.18453v1.png', '/abs/2311.18453', '/en/paper/hep-th--9901001v1/'):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 410, path)
            self.assertEqual(response['X-Robots-Tag'], 'noindex')
        self.assertContains(self.client.get('/en/paper/2311.18453v1/'), 'removed', status_code=410)

    def test_other_papers_are_untouched(self):
        self.assertFalse(takedown.names_removed('/en/paper/2311.18454v1/'))
        self.assertFalse(takedown.names_removed('/en/paper/2311.184531v1/'))

    def test_keep_leaves_it_out_of_lists(self):
        items = [{'arxiv_id': '2311.18453v1'}, {'arxiv_id': '2311.18454v1'}, {'arxiv_id': ''}]
        self.assertEqual(takedown.keep(items), items[1:])
        self.assertEqual(takedown.keep(['arxiv_2311.18453v1', 'doi_10.1/x'], key=lambda r: r), ['doi_10.1/x'])

    def test_headless_summary_refuses_it(self):
        from . import consumers
        with mock.patch.object(consumers, 'HeadlessSummary') as headless:
            consumers.summarize_now('2311.18453v1', 'en')
        headless.assert_not_called()

    def test_command_counts_then_deletes_and_keeps_the_readers_history(self):
        paper = ArxivPaper.objects.create(arxiv_id='2311.18453v1', title='T', abstract='A')
        other = ArxivPaper.objects.create(arxiv_id='2311.18454v1', title='U', abstract='B')
        SummaryPaper.objects.create(paper=paper, lang='en', summary='S')
        PaperText.objects.create(arxiv_id='2311.18453v1', text='x', source='pdf')
        user = User.objects.create_user('reader', 'r@example.com', 'pw')
        visit = PaperVisit.objects.create(user=user, arxiv_id='2311.18453v1', paper=paper)
        Generated.objects.create(kind='neighbours', key='2311.18453v1', status='done', content='{}')
        mine = Generated.objects.create(kind='refcheck', key='2311.18453v1', status='done', content='{}', user=user)
        out = StringIO()
        call_command('takedown', stdout=out)
        self.assertIn('ArxivPaper: 1', out.getvalue())
        self.assertTrue(ArxivPaper.objects.filter(pk=paper.pk).exists())
        call_command('takedown', '--delete', stdout=StringIO())
        self.assertFalse(ArxivPaper.objects.filter(pk=paper.pk).exists())
        self.assertFalse(SummaryPaper.objects.exists())
        self.assertFalse(PaperText.objects.exists())
        self.assertTrue(ArxivPaper.objects.filter(pk=other.pk).exists())
        self.assertEqual(list(Generated.objects.values_list('pk', flat=True)), [mine.pk])
        visit.refresh_from_db()
        self.assertIsNone(visit.paper_id)

    def test_saving_in_the_admin_removes_and_deletes(self):
        staff = User.objects.create_superuser('boss', 'b@example.com', 'pw')
        self.client.force_login(staff)
        ArxivPaper.objects.create(arxiv_id='2402.00001v2', title='T', abstract='A')
        response = self.client.post('/admin/summarizer/removedpaper/add/', {
            'arxiv_id': 'arXiv:2402.00001v2', 'requested_by': 'An author', 'contact': '', 'reason': ''})
        self.assertEqual(response.status_code, 302)
        row = RemovedPaper.objects.get(arxiv_id='2402.00001')
        self.assertIn('ArxivPaper 1', row.purged)
        self.assertFalse(ArxivPaper.objects.filter(arxiv_id='2402.00001v2').exists())
        self.assertEqual(self.client.get('/en/paper/2402.00001v2/').status_code, 410)
        bad = self.client.post('/admin/summarizer/removedpaper/add/', {'arxiv_id': 'not an id'})
        self.assertEqual(bad.status_code, 200)
        self.assertFalse(RemovedPaper.objects.filter(arxiv_id='not an id').exists())


@override_settings(CHANNEL_LAYERS={'default': {'BACKEND': 'channels.layers.InMemoryChannelLayer'}})
class TakedownSocketTests(TransactionTestCase):
    def test_the_page_socket_closes_at_once(self):
        from channels.routing import URLRouter
        from .routing import websocket_urlpatterns
        self.addCleanup(takedown.forget)
        RemovedPaper.objects.get_or_create(arxiv_id='2311.18453')

        async def connect():
            communicator = WebsocketCommunicator(URLRouter(websocket_urlpatterns), '/ws/arxivid/2311.18453v1/en/')
            connected, _code = await communicator.connect()
            await communicator.disconnect()
            return connected

        self.assertFalse(async_to_sync(connect)())


class TakedownListsAndToolsTests(TestCase):
    """A removed paper is left out of the lists of other pages and unknown to the tools."""

    def setUp(self):
        cache.clear()
        self.addCleanup(takedown.forget)
        RemovedPaper.objects.get_or_create(arxiv_id='2311.18453')

    def test_the_arxiv_relay_drops_its_entry(self):
        feed = (b'<feed><title>x</title><entry><id>http://arxiv.org/abs/2311.18453v1</id><title>Gone</title></entry>\n'
                b'<entry><id>http://arxiv.org/abs/2311.18454v1</id><title>Kept</title></entry></feed>')
        out = takedown.strip_atom(feed)
        self.assertNotIn(b'Gone', out)
        self.assertIn(b'Kept', out)

    def test_search_leaves_it_out_even_from_the_cache(self):
        from . import sources, unified_search
        rows = sources.SearchRows([{'key': '2311.18453v1', 'arxiv_id': '2311.18453v1'},
                                   {'key': '2311.18454v1', 'arxiv_id': '2311.18454v1'}], has_more=True)
        with mock.patch.object(unified_search, 'arxiv_results', return_value=rows), \
                mock.patch.object(sources, 'search', return_value=sources.SearchRows([])):
            found, failed = unified_search.search('tourism maldives')
        self.assertEqual([p['arxiv_id'] for p in found], ['2311.18454v1'])
        self.assertTrue(found.has_more)

    def test_trends_and_letters_leave_it_out(self):
        import datetime
        import json
        from . import letters, trends
        from .models import Letter, RisingTopics
        RisingTopics.objects.create(scope='econ', lang='en', day=datetime.date(2026, 11, 23), content=json.dumps(
            {'topics': [{'title': 'T', 'ids': ['2311.18453', '2311.18454'],
                         'papers': [{'arxiv_id': '2311.18453', 'title': 'Gone'}, {'arxiv_id': '2311.18454', 'title': 'Kept'}]}]}))
        _day, topics = trends.topics_of('econ', 'en')
        self.assertEqual(topics[0]['ids'], ['2311.18454'])
        self.assertEqual([p['title'] for p in topics[0]['papers']], ['Kept'])
        letter = Letter(topic=next(iter(letters.TOPICS)), lang='en', day=datetime.date(2026, 11, 23), title='L',
                        content=json.dumps({'papers': {'2311.18453v1': 'Gone', '2311.18454v1': 'Kept'},
                                            'order': ['2311.18453v1', '2311.18454v1'],
                                            'sections': [{'heading': 'H', 'text': 't', 'papers': ['2311.18453v1', '2311.18454v1']}],
                                            'earlier': {'2311.18454v1': [{'arxiv_id': '2311.18453v1', 'title': 'Gone'}]}}))
        context = letters.letter_context(letter)
        links = context['sections'][0]['links']
        self.assertEqual([l['title'] for l in links], ['Kept'])
        self.assertEqual(links[0]['earlier'], [])
        self.assertEqual(context['chat_ids'], '2311.18454v1')

    def test_tools_do_not_know_it(self):
        import asyncio
        from . import exports, library, utils
        self.assertEqual(asyncio.run(utils.get_arxiv_metadata('2311.18453v1'))[0], 0)
        self.assertIsNone(exports.paper_meta('2311.18453v1', fallback={'title': 'Gone'}))
        with mock.patch('summarizer.library.requests.get') as get:
            self.assertEqual(library.lookup_many(['2311.18453v1']), {})
        get.assert_not_called()

    def test_pages_say_how_to_ask(self):
        self.assertContains(self.client.get('/fr/faq/'), 'Je suis auteur')
        self.assertContains(self.client.get('/en/legal-notice/'), 'Removal of a paper')
        self.assertContains(self.client.get('/fr/paper/2311.18453v1/'), 'Article retiré', status_code=410)


class TakedownCoverageTests(TestCase):
    def test_every_model_naming_a_paper_is_deleted_or_kept_on_purpose(self):
        """A new model with an arxiv_id, or a key to ArxivPaper, must say what a removal does to it."""
        from django.apps import apps
        from django.db import models
        from .models import ArxivPaper
        cascade = set()
        for model in apps.get_app_config('summarizer').get_models():
            for field in model._meta.get_fields():
                if (isinstance(field, models.ForeignKey) and field.related_model is ArxivPaper
                        and field.remote_field.on_delete is models.CASCADE):
                    cascade.add(model.__name__)
        cascade.discard('PaperVisit')  # unlinked first, see KEPT
        known = set(takedown.DELETED) | set(takedown.KEPT) | cascade | {'ArxivPaper', 'RemovedPaper'}
        naming = set()
        for model in apps.get_app_config('summarizer').get_models():
            for field in model._meta.get_fields():
                if field.name == 'arxiv_id' or (isinstance(field, models.ForeignKey) and field.related_model is ArxivPaper):
                    naming.add(model.__name__)
        self.assertEqual(sorted(naming - known), [], 'add them to takedown.DELETED or takedown.KEPT')

    def test_queued_author_emails_are_rejected_and_posts_reported(self):
        from .models import BlueskyPost, Prospect
        self.addCleanup(takedown.forget)
        RemovedPaper.objects.get_or_create(arxiv_id='2311.18453')
        pending = Prospect.objects.create(arxiv_id='2311.18453v1', email='a@example.com', status='pending')
        sent = Prospect.objects.create(arxiv_id='2311.18453v1', email='b@example.com', status='sent')
        BlueskyPost.objects.create(topic='ai', kind='paper', key='2311.18453v1', account='x', uri='at://post/1')
        counts, mentions = takedown.purge(['2311.18453'])
        pending.refresh_from_db()
        sent.refresh_from_db()
        self.assertEqual((pending.status, sent.status), ('rejected', 'sent'))
        self.assertIn(('Prospect', 1), counts)
        self.assertTrue(any('at://post/1' in m for m in mentions))

    def test_approved_emails_are_not_sent_for_a_removed_paper_nor_to_who_asked(self):
        import datetime
        from django.utils import timezone
        from . import outreach
        from .models import Prospect
        self.addCleanup(takedown.forget)
        RemovedPaper.objects.update_or_create(arxiv_id='2311.18453', defaults={'contact': 'Asker@example.com'})
        now = timezone.now()
        gone = Prospect.objects.create(arxiv_id='2311.18453v1', email='a@example.com', status='approved', decided=now)
        asker = Prospect.objects.create(arxiv_id='2501.00001v1', email='asker@example.com', status='approved', decided=now)
        other = Prospect.objects.create(arxiv_id='2501.00002v1', email='c@example.com', status='approved',
                                        decided=now + datetime.timedelta(seconds=1))
        with mock.patch.object(outreach, 'send_one') as send:
            self.assertEqual(outreach.send_approved(now, 10), 1)
        send.assert_called_once()
        self.assertEqual(send.call_args[0][0].pk, other.pk)
        for row in (gone, asker):
            row.refresh_from_db()
            self.assertEqual(row.status, 'rejected')

    def test_a_process_on_an_old_list_still_refuses_to_rebuild_it(self):
        import asyncio
        from . import utils
        takedown._cache.update(ids=frozenset(), at=10 ** 12)  # a list read before the removal, still fresh
        self.addCleanup(takedown.forget)
        # the row of migration 0131, there before the test (a row written in the test's transaction would lock
        # SQLite against the lookup's thread)
        self.assertTrue(RemovedPaper.objects.filter(arxiv_id='2311.18453').exists())
        self.assertFalse(takedown.removed('2311.18453v1'))
        self.assertEqual(asyncio.run(utils.get_arxiv_metadata('2311.18453v1'))[0], 0)
