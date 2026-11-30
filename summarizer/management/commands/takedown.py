from django.core.management.base import BaseCommand

from summarizer import takedown


class Command(BaseCommand):
    help = ('Delete what the site keeps of the removed papers (RemovedPaper, admin "Articles retirés"; saving one '
            'there already does it). Without --delete, only counts. Users\' own rows are kept; the generated pages '
            'and letters still naming a paper are listed to be read by hand.')

    def add_arguments(self, parser):
        parser.add_argument('--delete', action='store_true')

    def handle(self, *args, **options):
        counts, mentions = takedown.purge(takedown.ids(), delete=options['delete'])
        for name, n in counts:
            self.stdout.write('%s: %d%s' % (name, n, ' deleted' if options['delete'] else ''))
        for m in mentions:
            self.stdout.write('  names it: ' + m)
        if not options['delete']:
            self.stdout.write('Dry run: --delete to delete.')
