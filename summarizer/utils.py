from ipaddress import ip_address
import time
import requests
from .models import ArxivPaper, SummaryPaper, PickledData, AIassistant, PaperScore, Author, PaperAuthor, SiteSettings
from . import keypoints, sources, usage
from django.contrib.auth.models import User, AnonymousUser
import asyncio
from asgiref.sync import sync_to_async,async_to_sync
from channels.db import database_sync_to_async
import pdfminer
from io import StringIO
#from pdfminer.high_level import PDFResourceManager, PDFPageInterpreter, extract_pages
from pdfminer.pdfinterp import PDFResourceManager, PDFPageInterpreter
from pdfminer.converter import TextConverter
from pdfminer.layout import LAParams
from pdfminer.pdfpage import PDFPage
from django.shortcuts import redirect,HttpResponseRedirect
from django.urls import reverse
from channels.layers import get_channel_layer
import re
from django.http import HttpResponse
import os
from django.conf import settings
import ast
import json
from html.parser import HTMLParser
import pickle
from django.utils.translation import get_language_info
import nltk
from xml.etree import ElementTree
import urllib, urllib.request
import math
import aiohttp
#from bs4 import BeautifulSoup

channel_layer = get_channel_layer()
temp=0.3

def run_group(arxiv_id, language):
    """Channel group and cache lock of a running summary: one per paper and language,
    so a summary being written in English never holds back a reader asking for French."""
    return "ar_%s_%s" % (arxiv_id, language)

def ai_models():
    """(free model, paid model), set in the admin (SiteSettings)."""
    cfg = SiteSettings.current()
    return cfg.model_free, cfg.model_paid

def chat_params(paid, max_tokens):
    #reasoning models: no temperature/penalties, max_completion_tokens includes reasoning tokens
    if paid:
        return {"max_completion_tokens": max_tokens+2000, "reasoning_effort": "low"}
    return {"max_completion_tokens": max_tokens, "reasoning_effort": "none"}
method="fromembeddingsandabstract"#"fromembeddings"#"langchain"#quentin

import pdfkit
#from django.shortcuts import render
#from django.http import HttpResponse
from django.template.loader import get_template

def generate_pdf(request,arxiv_id,lang,local_date):
    # Define the HTML template
    if ArxivPaper.objects.filter(arxiv_id=arxiv_id).exists():
        paper=ArxivPaper.objects.filter(arxiv_id=arxiv_id)[0]
        print('gennnnnnnnnn',lang)
        if SummaryPaper.objects.filter(paper=paper,lang=lang).exists():
            print('gennnnnnnnnn1')
            sumpaper=SummaryPaper.objects.filter(paper=paper,lang=lang)[0]
        elif SummaryPaper.objects.filter(paper=paper,lang='en').exists():
            print('enffdddfdfdf')
            sumpaper=SummaryPaper.objects.filter(paper=paper,lang='en')[0]
        else:
            sumpaper=''
            print('no summaries yet')

        if sumpaper:
            if (sumpaper.notes is not None) and (sumpaper.notes != "") and (sumpaper.notes != "['']") and (sumpaper.notes != 'Error: needs to be re-run'):
                print('nnnnnnoooottees',sumpaper.notes)
                try:
                    notes = ast.literal_eval(sumpaper.notes)
                    notes2=[]
                    for note in notes:
                        noteb=note.replace('•', '').strip()
                        if noteb.startswith("-"):
                            noteb = noteb[1:]
                        notes2.append(noteb)
                    #notes2 = [note.replace('•', '') for note in notes]

                except ValueError:
                    # Handle the error by returning a response with an error message to the user
                    return HttpResponse("Invalid input: 'notes' attribute is not a valid Python literal.")
            else:
                notes='No notes yet'
                notes2=''

            if paper.link_doi:
                link=paper.link_doi
            else:
                link=paper.link_homepage

            if (sumpaper.keywords is not None) and (sumpaper.keywords != "") and (sumpaper.keywords != "['']"):
                print('keywords',sumpaper.keywords)
                try:
                    keywords_str = sumpaper.keywords.strip()  # Remove any leading or trailing whitespace
                    keywords_list = [keyword.strip() for keyword in keywords_str.split(',')]  # Split the keywords string into a list
                    #keywords_repr = ", ".join([fr"r'{keyword}'" for keyword in keywords_list])
                    keywords_repr = json.dumps(keywords_list)
                    keywords = json.loads(keywords_repr)
                    #keywords_repr = ", ".join([f"'{keyword}'" for keyword in keywords_list])  # Enclose each keyword in quotes and join the list with commas
                    #keywords = ast.literal_eval('[' + keywords_repr + ']')  # Evaluate the resulting string as a Python list
                    #keywords = ast.literal_eval('['+sumpaper.keywords+']')
                except ValueError:
                    # Handle the error by returning a response with an error message to the user
                    return HttpResponse("Invalid input: 'keywords' attribute is not a valid Python literal.")
            else:
                keywords=''

            from django.utils import timezone
            now = timezone.localtime(timezone.now()).strftime("%B %d, %Y %I:%M %p")
            print('now',now)

            template_path = 'summarizer/templatepdf.html'
            context = {'link':link,'paper':paper,'sumpaper':sumpaper,'notes':notes,'keywords':keywords,'now':local_date}
            # Render the HTML template
            template = get_template(template_path)
            html = template.render(context)
            # Configure pdfkit options
            options = {
                'quiet':'',
                'page-size': 'Letter',
                'margin-top': '0.75in',
                'margin-right': '0.75in',
                'margin-bottom': '0.75in',
                'margin-left': '0.75in',
                #'run-script':'MathJax.Hub.Config({"HTML-CSS": {scale: 200}}); MathJax.Hub.Queue(["Rerender", MathJax.Hub], function () {window.status="finished"})',
                'window-status': 'finished',
                #'javascript-delay': '5000'
                }
            # Convert HTML to PDF using pdfkit
            if 'ON_HEROKU' in os.environ:
                config = pdfkit.configuration(wkhtmltopdf='bin/wkhtmltopdf')
                pdf = pdfkit.from_string(html, False, options=options,configuration=config)
            else:
                pdf = pdfkit.from_string(html, False, options=options)

            #pdfkit.from_string(html_string, output_file, configuration=config)

            #pdf = pdfkit.from_string(html, False, options=options,configuration=config)
            # Create a response with the PDF file
            response = HttpResponse(pdf, content_type='application/pdf')
            filename="SummarizePaper-"+str(arxiv_id)+"-"+lang+".pdf"
            response['Content-Disposition'] = 'attachment; filename=%s' % filename  # force browser to download file
            #response['Content-Disposition'] = 'attachment; filename="my_pdf.pdf"'
            return response
        else:
            print('no paper')

            return HttpResponseRedirect(reverse('arxividpage', args=(arxiv_id,)))


def updatearvixdatapaper(arxiv_id,arxiv_dict):

        authors = []
        for author_name,aff in zip(arxiv_dict['authors'],arxiv_dict['affiliation']):
            try:
                author, createdauthor = Author.objects.get_or_create(name=author_name,affiliation=aff)
            except Exception as e:
                # handle the exception here
                print("An error occurred while getting or creating the author:", e)

            #author.affiliation = aff
            #author.save()
            #except Author.DoesNotExist:
            #    author = Author.objects.create(name=author_name, affiliation=aff)
            #author, created = Author.objects.get_or_create(name=author_name,affiliation=aff)
            authors.append(author)

        print('a',arxiv_dict['abstract'])
        arxiv_dict['abstract']=arxiv_dict['abstract'].replace('\n',' ')
        #input('llll')

        paper, created = ArxivPaper.objects.update_or_create(
            arxiv_id=arxiv_id,
            defaults={'link_homepage':arxiv_dict['link_homepage'], 'title':arxiv_dict['title'], 'link_doi':arxiv_dict['link_doi'], 'abstract':arxiv_dict['abstract'], 'category':arxiv_dict['category'], 'updated':arxiv_dict['updated'], 'published_arxiv':arxiv_dict['published_arxiv'], 'journal_ref':arxiv_dict['journal_ref'], 'comments':arxiv_dict['comments'],'license':arxiv_dict['license']}
        )

        # one link per (author, paper), at the author's first place: two people with the same name and affiliation
        # are one Author (770 names with three such pairs in BESIII's 2611.36215, whose summaries all failed on
        # the duplicate key), and an author moved by a new version keeps a link at the old place
        seen = set()
        for i, author in enumerate(authors):
            if author.pk in seen:
                continue
            seen.add(author.pk)
            PaperAuthor.objects.update_or_create(author=author, paper=paper, defaults={'author_order': i})

        #authors_ids = [autho.id for autho in authors]
        #.set(authors_ids)
        #paper.authors.set(arxiv_dict['authors'])
        paper.save()

        #print('retdd',created)
        #'authors':arxiv_dict['authors'],'affiliation':arxiv_dict['affiliation']
        return paper,created

def openaipricing(model_name):
    #return cost per token in dollars
    if 'davinci' in model_name:
        cost=0.02
    elif 'babbage' in model_name:
        cost=0.0005
    elif 'curie' in model_name:
        cost=0.002
    elif 'ada' in model_name:
        cost=0.0004
    elif 'turbo' in model_name:
        cost=0.002
    else:
        cost=1.

    return cost/1000.

def nchars_leq_ntokens_approx(maxTokens):
    #returns a number of characters very likely to correspond <= maxTokens
    sqrt_margin = 0.5
    lin_margin = 1.010175047 #= e - 1.001 - sqrt(1 - sqrt_margin) #ensures return 1 when maxTokens=1
    return max( 0, int(maxTokens*math.exp(1) - lin_margin - math.sqrt(max(0,maxTokens - sqrt_margin) ) ))

def clean_lay_summary(text):
    """Plain-text layman summary: no markdown, a blank line before the definitions."""
    text = text.replace('**', '').replace('__', '')
    text = re.sub(r'^\s*#+\s*', '', text, flags=re.M)
    text = re.sub(r'[ \t]+\n', '\n', text).strip()
    match = re.search(r'^\s*(D[ée]finitions?)\s*:?', text, flags=re.M | re.I)
    if match:
        text = text[:match.start()].strip() + '\n\n' + text[match.start():].strip()
    return re.sub(r'\n{3,}', '\n\n', text)

BLOG_TAGS = {'h2', 'h3', 'p', 'ul', 'ol', 'li', 'strong', 'em', 'b', 'i', 'br'}
BLOG_BLOCKS = ('h2', 'h3', 'p', 'ul', 'ol')

def clean_blog_html(text, truncated=False):
    """Safe, complete blog HTML from the model output.

    Only a few formatting tags survive (the blog is rendered with |safe), bare
    paragraphs get <p> tags, and when the model hit its token limit the
    unfinished last block is dropped.
    """
    from bs4 import BeautifulSoup
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```[a-z]*\s*|\s*```$', '', text)
    blocks = []
    for block in re.split(r'\n\s*\n', text):
        block = block.strip()
        if not block:
            continue
        if not re.match(r'<(%s)\b' % '|'.join(BLOG_BLOCKS), block, flags=re.I):
            block = '<p>%s</p>' % block
        blocks.append(block)
    if truncated and len(blocks) > 1:
        blocks = blocks[:-1]
    soup = BeautifulSoup('\n'.join(blocks), 'html.parser')
    for tag in soup.find_all(['script', 'style']):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.name not in BLOG_TAGS:
            tag.unwrap()
        else:
            tag.attrs = {}
    html = str(soup).strip()
    # a heading with nothing after it is a leftover of the cut
    return re.sub(r'(\s*<h[23]>[^<]*</h[23]>)+\s*$', '', html)

def ensure_nltk_punkt():
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')

def get_client_ip(request):
    from .access import client_ip
    return client_ip(request)
    
def readpaper(arxiv_id):
    paper=ArxivPaper.objects.prefetch_related('authors').filter(arxiv_id=arxiv_id)[0]

    return paper

def getpaperabstract(arxiv_id):
    paperabstract=ArxivPaper.objects.filter(arxiv_id=arxiv_id).values_list('abstract',flat=True)[0]

    return paperabstract

def getlicense(arxiv_id):
    license=ArxivPaper.objects.filter(arxiv_id=arxiv_id).values_list('license',flat=True)[0]

    return license

def getpaper(arxiv_id):
    paper=ArxivPaper.objects.filter(arxiv_id=arxiv_id)[0]

    return paper

def getallpaperstoredo(certain_date):
    print('in redo')

    allpaper = ArxivPaper.objects.filter(created__lt=certain_date)
    #allpaper = ArxivPaper.objects.all()

    #allpapers = ArxivPaper.objects.filter(da)
    
    #print('all',allpapers)
    return allpaper

def getallpapers(cat):
    if cat != '':#for now we look everywhere to be changed
        print('in cat')
        allpapers = ArxivPaper.objects.filter(category=cat)
    else:
        print('not in cat')
        allpapers = ArxivPaper.objects.all()

    print('all',allpapers)
    return allpapers

def getpapersfromlist(list):
    for i in range(len(list)):
        list[i] = list[i].replace('/', '--')

    print('list',list)    

    allpapers = ArxivPaper.objects.filter(arxiv_id__in=list)
    
    return allpapers

def getuserinst(user):
    if User.objects.filter(username=user).exists():
        userinst = User.objects.get(username=user)
        # Do something with the admin_user instance
    else:
        userinst = None# AnonymousUser()

    return userinst

def storeconversation(arxiv_id,query,response,user,lang,ip=None):

    if ip:
        AIassistant.objects.create(
            arxiv_id=arxiv_id,
            query=query,
            ip_address=ip,
            response=response,
            user=user,
            lang=lang
        )
    else:
        AIassistant.objects.create(
            arxiv_id=arxiv_id,
            query=query,
            response=response,
            user=user,
            lang=lang
        )

def getconversationmemory(arxiv_id,user,lang,ip,nb_mem):

    if user != None:
        conv=AIassistant.objects.filter(
            arxiv_id=arxiv_id,
            user=user,
            lang=lang
        ).order_by('-created')[:nb_mem]
    else:
        conv=AIassistant.objects.filter(
            arxiv_id=arxiv_id,
            ip_address=ip,
            lang=lang
        ).order_by('-created')[:nb_mem]

    return conv

def has_paper_text(arxiv_id):
    """Whether the paper was already read (text stored, or an index from before PaperText)."""
    from .models import PaperText
    return (PaperText.objects.filter(arxiv_id=arxiv_id).exists()
            or PickledData.objects.filter(arxiv_id=arxiv_id).exists())


async def read_paper(arxiv_id, pdf_url):
    """Full text of a paper whose rights let us read it (see tdm.py): arXiv HTML when it exists, else the PDF.

    Papers from other sources are read by sources.full_text (publisher XML, then PDF)."""
    from .paper_source import fetch_arxiv_html
    from . import sources, tdm
    if sources.is_external(arxiv_id):
        return await asyncio.to_thread(sources.in_thread, sources.full_text, arxiv_id)
    text = await asyncio.to_thread(fetch_arxiv_html, arxiv_id)
    if text:
        return text, 'html'
    response = await asyncio.to_thread(requests.get, pdf_url, timeout=120, headers={'User-Agent': sources.USER_AGENT})
    if tdm.document_reserves(response.headers):
        return '', 'abstract'
    text, _ = await extract_text_from_pdf(response.content)
    return text, 'pdf'

async def createindex(arxiv_id,book_text,api_key,source='pdf'):
    """Keep the text that was read: the assistant answers from it (see paper_source.py).

    Closest papers come from one embedding of the title and abstract (similar.py),
    so no per-chunk FAISS index is built any more.
    """
    from .paper_source import store_text
    await sync_to_async(store_text)(arxiv_id, book_text, source)
    return True

def construct_prompt(documents, question, language, mem,mul=None):

    li = get_language_info(language)
    language2 = li['name']

    PROMPT_TEMPLATE = """
    =========== BEGIN DOCUMENTS =============
    {documents}
    ============ END DOCUMENTS ==============

    Question: {question}
    """
    if language != 'en' and not 'TRANSLATE' in question and not 'TRADUIRE' in question:
        PROMPT_TEMPLATE += """FINAL ANSWER IN """+language2

    return PROMPT_TEMPLATE.format(
        documents="\n".join([construct_document_prompt(d,mul) for d in documents]),
        question=question,
        mem=mem
    )

def filter_documents(documents):
    MIN_DOCUMENT_LENGTH = 20

    return [d for d in documents if len(d.page_content) > MIN_DOCUMENT_LENGTH]


def construct_document_prompt(document,mul=None):

    DOCUMENT_TEMPLATE = """
    ------------ BEGIN DOCUMENT -------------
    {content}
    ------------- END DOCUMENT --------------
    """

    DOCUMENT_TEMPLATE_WITH_SOURCE = """
    ------------ BEGIN DOCUMENT -------------
    --------------- CONTENT -----------------
    {content}
    ---------------- SOURCE -----------------
    {source}
    ------------- END DOCUMENT --------------
    """
    
    if mul:
        return DOCUMENT_TEMPLATE_WITH_SOURCE.format(content=document.page_content, source=document.metadata["arxiv_id"])
    else:
        return DOCUMENT_TEMPLATE.format(content=document.page_content)

    #return DOCUMENT_TEMPLATE.format(content=document.page_content, source=document.metadata["arxiv_id"])


class MLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.strict = False
        self.convert_charrefs = True
        self.text = StringIO()
        self.in_h1_tag = False

    def handle_starttag(self, tag, attrs):
        if tag == 'h1':
            self.in_h1_tag = True

    def handle_endtag(self, tag):
        if tag == 'h1':
            self.in_h1_tag = False

    def handle_data(self, d):
        if self.in_h1_tag:
            self.text.write('<b>{}</b>'.format(d))
        else:
            self.text.write(d)

    def get_data(self):
        return self.text.getvalue()

def strip_tags(html):
    s = MLStripper()
    s.feed(html)
    return s.get_data()

def summary_pdf2(arxiv_id,language):
    # Get the summary object from the database
    if ArxivPaper.objects.filter(arxiv_id=arxiv_id).exists():
        paper=ArxivPaper.objects.filter(arxiv_id=arxiv_id)[0]

        if SummaryPaper.objects.filter(paper=paper,lang=language).exists():
            sumpaper=SummaryPaper.objects.filter(paper=paper,lang=language)[0]
        elif SummaryPaper.objects.filter(paper=paper,lang='en').exists():
            sumpaper=SummaryPaper.objects.filter(paper=paper,lang='en')[0]
        else:
            sumpaper=''
            print('no summaries yet')

        print('paper',paper.title)
        # Generate the PDF file using reportlab
        #response = HttpResponse(content_type='application/pdf')
        #response = FileResponse(content_type='application/pdf')
        #response['Content-Disposition'] = f'attachment; filename="SummarizePaper-{str(arxiv_id)}.pdf"'
        #filename="SummarizePaper-"+str(arxiv_id)+".pdf"
        #response = HttpResponse(content_type="application/pdf")
        #response['Content-Disposition'] = 'attachment; filename=%s' % filename
        # Create the PDF canvas
        from fpdf import FPDF, HTMLMixin
        from io import BytesIO

        #import latexcodec
        #from pylatexenc.latex2text import LatexNodes2Text
        #buffer = BytesIO()

        #print('osss',os.path.join(settings.BASE_DIR, "font", 'DejaVuSansCondensed.ttf'))
        class MyPDF(FPDF, HTMLMixin):
            def __init__(self):
                super().__init__(orientation='P', unit='mm', format='A4')
                #self.add_font('DejaVu', '', 'font/DejaVuSansCondensed.ttf', uni=True)
                print('os.path.join(settings.BASE_DIR, "font", "DejaVuSansCondensed.ttf")',os.path.join(settings.BASE_DIR, "font", 'DejaVuSansCondensed.ttf'))
                self.add_font('DejaVu', '', "font/DejaVuSansCondensed.ttf", uni=True)
                self.add_font('DejaVu', 'B', "font/DejaVuSansCondensed-Bold.ttf", uni=True)
                self.add_font('DejaVu', 'I', "font/DejaVuSansCondensed-Oblique.ttf", uni=True)
                #self.add_font('DejaVu', 'B', os.path.join(settings.BASE_DIR, "font", 'DejaVuSansCondensed-Bold.ttf'), uni=True)

                self.add_page()
                #self.set_font("Arial", size=12)
                #self.set_font("Helvetica", size=12)

            #def header(self):
            #    self.set_font("DejaVu", "B", size=14)
            #    #self.set_font("Arial","B", size=14)
            #    self.cell(0, 10, "Made from SummarizePaper.com for " + sources.label(str(arxiv_id)), 1, 0, "C")
            #    self.ln(20)

            def paperdet(self, title, text, url):
                #self.set_font("DejaVu", "I", size=12)
                self.set_font("Arial","I", size=12)
                self.cell(0, 10, "Title: "+title, 0, 1)
                self.set_font("Arial", size=10)

        pdf = MyPDF()

        if paper.link_doi:
            link=paper.link_doi
        else:
            link=paper.link_homepage

        #pdf.paperdet(paper.title.strip(), paper.abstract.lstrip().rstrip(),str(link).strip())

        pdf.set_font('helvetica', size=12)
        pdf.cell(txt="hello world")

        #out=pdf.output(dest='S')
        #print('resp',out)

        #pdf.output(BytesIO())
        file = BytesIO()
        pdf.output(file)
        return file.getvalue()
        #out = pdf.output()  # Probably what you want
        #out=pdf.output(dest='S').encode('latin-1')

        #stream = BytesIO(byte_string)
        #buffer = BytesIO(out.encode('utf-8'))
        #response.write(buffer.getvalue())

        #print('buf',buffer)
        #pdf.output(buffer.getvalue())
        #pdf_bytes = buffer.getvalue()
        #buffer.close()
        #return pdf_bytes
        #pdf.output('filename.pdf', 'F')
        #response = HttpResponse(bytes(out), content_type='application/pdf')
        #response['Content-Disposition'] = "attachment; filename=myfilename.pdf"
        #return response

        #return out

    else:
        print('no paper')

        return HttpResponseRedirect(reverse('arxividpage', args=(arxiv_id,)))

def summary_pdf(arxiv_id,language):
    # Get the summary object from the database
    if ArxivPaper.objects.filter(arxiv_id=arxiv_id).exists():
        paper=ArxivPaper.objects.filter(arxiv_id=arxiv_id)[0]

        if SummaryPaper.objects.filter(paper=paper,lang=language).exists():
            sumpaper=SummaryPaper.objects.filter(paper=paper,lang=language)[0]
        elif SummaryPaper.objects.filter(paper=paper,lang='en').exists():
            sumpaper=SummaryPaper.objects.filter(paper=paper,lang='en')[0]
        else:
            sumpaper=''
            print('no summaries yet')

        print('paper',paper.title)
        # Generate the PDF file using reportlab
        #response = HttpResponse(content_type='application/pdf')
        #response = FileResponse(content_type='application/pdf')
        #response['Content-Disposition'] = f'attachment; filename="SummarizePaper-{str(arxiv_id)}.pdf"'
        #filename="SummarizePaper-"+str(arxiv_id)+".pdf"
        #response = HttpResponse(content_type="application/pdf")
        #response['Content-Disposition'] = 'attachment; filename=%s' % filename
        # Create the PDF canvas
        from fpdf import FPDF, HTMLMixin
        from io import BytesIO

        #import latexcodec
        from pylatexenc.latex2text import LatexNodes2Text
        latex_converter = LatexNodes2Text()

        #print('osss',os.path.join(settings.BASE_DIR, "font", 'DejaVuSansCondensed.ttf'))
        class MyPDF(FPDF, HTMLMixin):
            def __init__(self):
                super().__init__(orientation='P', unit='mm', format='A4')
                #self.add_font('DejaVu', '', 'font/DejaVuSansCondensed.ttf', uni=True)
                print('os.path.join(settings.BASE_DIR, "font", "DejaVuSansCondensed.ttf")',os.path.join(settings.BASE_DIR, "font", 'DejaVuSansCondensed.ttf'))
                self.add_font('DejaVu', '', "font/DejaVuSansCondensed.ttf", uni=True)
                self.add_font('DejaVu', 'B', "font/DejaVuSansCondensed-Bold.ttf", uni=True)
                self.add_font('DejaVu', 'I', "font/DejaVuSansCondensed-Oblique.ttf", uni=True)
                #self.add_font('DejaVu', 'B', os.path.join(settings.BASE_DIR, "font", 'DejaVuSansCondensed-Bold.ttf'), uni=True)

                self.add_page()
                #self.set_font("Arial", size=12)
                self.set_font("Helvetica", size=12)


            def header(self):
                self.set_font("DejaVu", "B", size=14)
                #self.set_font("Arial","B", size=14)
                self.cell(0, 10, "Made from SummarizePaper.com for " + sources.label(str(arxiv_id)), 1, 0, "C")
                self.ln(20)

            def paperdet(self, title, text, url):
                self.set_font("DejaVu", "I", size=12)
                #self.set_font("Arial","I", size=12)
                self.cell(0, 10, "Title: "+title, 0, 1)
                self.set_font("DejaVu", size=10)

                #self.multi_cell(0, 5, "Abstract: "+str(LatexNodes2Text().latex_to_text(text.encode("utf-8"))))
                #text_str = latex2text(text)
                #self.set_font("DejaVu", "B", size=14)


                # Convert the LaTeX code to plain text
                #print('latex_converter.latex_to_text(text)',latex_converter.latex_to_text(text))
                #text = latex_converter.latex_to_text(text)#.encode('latin-1')#.encode('utf-8')
                text = latex_converter.latex_to_text(text)#.encode('utf-8')
                self.multi_cell(0, 5, "Abstract: "+text)

                #self.set_font("Arial", "I", size=10)
                #self.cell(0, 10, "URL: ", 0, 0)

                # Get the x and y positions of the current cell

                #x, y = self.get_x(), self.get_y()

                # Set the font and color for the link
                self.set_text_color(0, 0, 255)
                self.set_font("Arial", "U", size=10)

                # Set the link target
                #link = self.add_link()
                self.write(10, url, url)

                # Reset the font and color
                self.set_font("Arial", size=10)
                self.set_text_color(0, 0, 0)

                # Add a line break
                self.ln(10)


            def section(self, title, text):
                self.set_font("DejaVu", "B", size=12)
                #self.set_font("Arial","B", size=12)
                self.cell(0, 10, title, 0, 1)
                self.set_font("DejaVu", size=12)
                #self.set_font("Arial", size=12)
                h1_text = re.search(r'<b>(.*?)</b>', text)
                if h1_text:
                    h1_text = h1_text.group(1)
                    #self.set_font("Arial","I", size=12)
                    self.set_font("DejaVu","I", size=12)
                    self.cell(0, 10, h1_text, 0, 1)
                    self.set_font("DejaVu", size=11)
                    #self.set_font("Arial", size=11)
                    # Remove the extracted h1 text from the text to avoid duplication
                    text = text.replace(f"<b>{h1_text}</b>", "")

                text = latex_converter.latex_to_text(text)#.encode('utf-8')

                self.multi_cell(0, 7, text)
                self.ln(10)

            def sectionhtml(self, title, html):
                #self.set_font("DejaVu", "B", size=12)
                self.set_font("DejaVu","B", size=12)
                self.cell(0, 10, title, 0, 1)
                self.set_font("DejaVu", size=11)
                texthtml="<font color='#000000'>"+html+"</font>"
                print('te',texthtml)
                self.write_html(texthtml)

                self.ln(10)



        pdf = MyPDF()

        # Add the first summary section to the document
        if paper.link_doi:
            link=paper.link_doi
        else:
            link=paper.link_homepage

        pdf.paperdet(paper.title.strip(), paper.abstract.lstrip().rstrip(),str(link).strip())

        if sumpaper:
            if sumpaper.summary:
                print('in comp sum')
                pdf.section("Comprehensive Summary", sumpaper.summary.lstrip().rstrip())

            # Add the second summary section to the document
            notesarr=''
            if sumpaper.notes:
                notes = sumpaper.notes.replace('•','')
                print('rrrr',notes)

                try:
                    notesarr = ast.literal_eval(notes)
                except ValueError:
                    # Handle the error by returning a response with an error message to the user
                    return HttpResponse("Invalid input: 'notes' attribute is not a valid Python literal.")

            notestr=''
            if notesarr:
                for note in notesarr:
                    notestr+='- '+keypoints.clean_point(note)+'\n'
                    print('n',note)

            if sumpaper.notes:
                pdf.section("Key Points", notestr)

            if sumpaper.lay_summary:

                pdf.section("Layman's summary", sumpaper.lay_summary.lstrip().rstrip())

            if sumpaper.blog:
                print('pap',sumpaper.blog)
                if 'ON_HEROKU' in os.environ:
                    pdf.sectionhtml("Blog Article", sumpaper.blog)
                else:
                    pdf.section("Blog Article", strip_tags(sumpaper.blog.lstrip().rstrip()))




        if 'ON_HEROKU' in os.environ:

            file = BytesIO()
            pdf.output(file)
            return file.getvalue()
        else:
            out=pdf.output(dest='S').encode('latin-1')
            return out

        #print('resp')

        #return out

    else:
        print('no paper')

        return HttpResponseRedirect(reverse('arxividpage', args=(arxiv_id,)))


def update_arxiv_paper(arxiv_id,summary):

    paper, created = ArxivPaper.objects.update_or_create(
        arxiv_id=arxiv_id,
        defaults={'summary': summary}
    )
    return paper, created



def summarizer(arxiv_id):
    total_steps = 10
    for i in range(total_steps):
        # Perform some action to update the loading message and progress

        progress = 100 * (i + 1) / total_steps
        print('jk',progress)
        #time.sleep(0.1)

        yield progress

'''
from concurrent.futures import ThreadPoolExecutor
from pdfminer.high_level import extract_pages

async def extract_pages_async(file):
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor() as pool:
        for page_layout in await loop.run_in_executor(pool, extract_pages, file):
            yield page_layout
'''

async def extract_pages2(file):

    async for page in agen(PDFPage.get_pages(file, caching=False)):
        yield page

async def extract_pages(file):
    print(type(file))
#    for page in PDFPage.get_pages(file, caching=True, check_extractable=True):
#        yield page
#        await asyncio.sleep(0)
    with file:
        for page in PDFPage.get_pages(file, caching=False):
            yield page
   
#from pdfminer.high_level import extract_pages as _extract_pages
#from pdfminer.layout import LTPage, LTTextContainer, LAParams
#from pdfminer.pdfparser import PDFParser
#from pdfminer.pdfdocument import PDFDocument

'''
async def extract_pages(pdf_file, laparams=None):
    reader = asyncio.StreamReader()
    reader_protocol = asyncio.StreamReaderProtocol(reader)
    await asyncio.ensure_future(pdf_file.readinto(reader_protocol))
    pdf_stream = BytesIO(reader_protocol.buffer.tobytes())
    
    parser = PDFParser(pdf_stream)
    document = PDFDocument(parser)
    
    laparams = laparams or LAParams()
    pages = _extract_pages(document, laparams=laparams)
    return [page for page in pages if isinstance(page, LTPage)]
'''
async def async_iter(generator):
    while True:
        try:
            yield await asyncio.wait_for(generator.__anext__(), timeout=1)
        except StopAsyncIteration:
            return
        except asyncio.TimeoutError:
            continue

#from pdfminer.high_level import extract_text_to_fp
#import aiofiles
'''
from io import BytesIO

async def extract_text_from_pdf2(pdf_file_path):
    loop = asyncio.get_running_loop()
    pdf_file = await aiofiles.open(pdf_file_path, 'rb')
    output_buffer = BytesIO()
    await loop.run_in_executor(None, extract_text_to_fp, pdf_file, output_buffer)
    text = output_buffer.getvalue().decode()
    pdf_file.close()
    return text
'''
#from async_generator import async_generator
#from pdfminer.high_level import extract_pages

#@async_generator
#async def async_extract_pages(pdf_file):
#    for page in extract_pages(pdf_file):
#        yield page


class WrappedStopIteration(Exception):
    """ "StopIteration" can't be transferred through a Future, so we need our own replacement"""
    pass


def nextwrap(it):
    try:
        return next(it)
    except StopIteration as e:
        raise WrappedStopIteration(e)


async def agen(it):
    loop = asyncio.get_running_loop()
    try:
        while True:
            v = await loop.run_in_executor(None, nextwrap, it)
            yield v
    except WrappedStopIteration:
        pass

def _pdf_bytes_to_text(pdf_bytes):
    #pdfminer is slow pure Python, keep it off the event loop (see extract_text_from_pdf)
    from io import BytesIO
    resource_manager = PDFResourceManager(caching=False)
    text_io = StringIO()
    text_converter = TextConverter(resource_manager, text_io, laparams=LAParams())
    page_interpreter = PDFPageInterpreter(resource_manager, text_converter)
    for page in PDFPage.get_pages(BytesIO(pdf_bytes)):
        page_interpreter.process_page(page)
    text = text_io.getvalue()
    text_converter.close()
    text_io.close()

    #drop references and acknowledgements
    ends = [text.find(marker) for marker in ("References", "REFERENCES", "Acknowledgements", "ACKNOWLEDGEMENTS")]
    ends = [e for e in ends if e > 0]
    endf = min(ends) if ends else -1
    return text[0:endf].strip()

async def extract_text_from_pdf(pdf_bytes):
    text = await asyncio.to_thread(_pdf_bytes_to_text, pdf_bytes)
    return [text, text]

async def send_message_now(arxiv_group_name,message):
    print('in sendmesnow')

    await channel_layer.group_send(
        arxiv_group_name, {"type": "progress_text_update", "message": message}
    )



async def summarize_book(arxiv_id, language, book_text, p, api_key):
    endpoint = "https://api.openai.com/v1/completions"

    message={}
    arxiv_group_name=run_group(arxiv_id, language)
    # Split the book into chunks of at most 4096 tokens
    print("len(book_text)",len(book_text))

    if method=="Quentin":
        chunk_size = 4096
        chunks = [book_text[i:i+chunk_size] for i in range(0, len(book_text), chunk_size)]

        # Send each chunk to the API for summarization
        summarized_chunks = []
        for chunk in chunks:
            prompt = f"summarize the following text in 100 words: {chunk}"
            print("prompt:",prompt)
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }
            response = requests.post(endpoint, headers=headers, json={"model": (await sync_to_async(ai_models)())[0], "prompt": prompt, "max_tokens": 400, "temperature": temp, "n":1, "stop":None}, timeout=300)

            try:
                print('in try1')
                if response.status_code != 200:
                    print("in1 ! 200")
                    raise Exception(f"Failed to summarize text: {response.text}")
            except Exception as e:
                print('in redirect1',str(e))
                # Redirect to the arxividpage and pass the error message
                return {
                    "error_message": str(e),
                }
                #return redirect('arxividpage', arxiv_id=arxiv_id, error_message="e1")#str(e))
                #return render(request, "summarizer/arxividpage.html", stuff_for_frontend)


            #if response.status_code != 200:
            #    raise Exception(f"Failed to summarize chunk: {response.text}")

            summarized_chunks.append(response.json()["choices"][0]["text"])
            print('yo:\n',response.json()["choices"][0]["text"])

        # Concatenate the summarized chunks and send the result to the API for further summarization

        print("beeeefffffooooooorrreee1")
        message["progress"] = 35
        message["loading_message"] = "Summarizing in progress..."
        c=asyncio.create_task(send_message_now(arxiv_group_name,message))

        #c=asyncio.create_task(channel_layer.group_send(arxiv_group_name, {"type": "progress_text_update", "message": message}))
        await c
        #time.sleep(10.)
        print("afffffteeeeeeeerrrrrdsdrrreee1")

        summarized_text = " ".join(summarized_chunks)
        print("len(summarized_text)",len(summarized_text))
        print('summarized_text',summarized_text)

        cont=1
        final_summarized_text=summarized_text
        i=0
        while cont==1:
            print('iiiiiiiiiiiiiiiii:\n',i)
            chunks2 = [final_summarized_text[i:i+chunk_size] for i in range(0, len(final_summarized_text), chunk_size)]

            summarized_chunks2 = []
            jj=0
            for chunk2 in chunks2:
                print('jjjjjjjjjjjjjj:\n',jj)

                prompt2 = f"Summarize the following text from a research article in 300 words: {chunk2}"
                headers2 = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}"
                }
                response2 = requests.post(endpoint, headers=headers2, json={"prompt": prompt2, "max_tokens": 500, "temperature": temp, "n":1, "stop":None}, timeout=300)

                #if response2.status_code != 200:
                #    raise Exception(f"Failed to summarize text: {response2.text}")
                    #it happens sometimes so to be treated...
                try:
                    print('in try')
                    if response2.status_code != 200:
                        print("in ! 200")
                        raise Exception(f"Failed to summarize text: {response2.text}")
                except Exception as e:
                    print('in redirect')
                    # Redirect to the arxividpage and pass the error message
                    return {
                        "error_message": str(e),
                    }                #return render(request, "summarizer/arxividpage.html", stuff_for_frontend)

                summarized_chunks2.append(response2.json()["choices"][0]["text"])
                jj+=1

            print('len summarized_chunks2',len(summarized_chunks2))


            print("beeeefffffooooooorrreee2")
            message["progress"] = 50
            message["loading_message"] = "Extracting key points..."
            c=asyncio.create_task(send_message_now(arxiv_group_name,message))

            #c=asyncio.create_task(channel_layer.group_send(arxiv_group_name, {"type": "progress_text_update", "message": message}))
            await c
            #time.sleep(10.)
            print("afffffteeeeeeeerrrrrdsdrrreee2")


            summarized_text2 = " ".join(summarized_chunks2)
            print('\nsummmmmmmmmmmmmmm\n',summarized_text2)
            if len(summarized_chunks2)==1:
            #if len(summarized_text2)<chunk_size:
                cont=0
                print('yes:\n',len(summarized_chunks2))
            else:
                print('no:\n',len(summarized_chunks2))
                final_summarized_text=summarized_text2#summarized_chunks2
            i+=1

        final_summarized_text = summarized_text2#response2.json()["choices"][0]["text"]
        print('yoyo:\n',final_summarized_text)

    elif method=='fromembeddingsandabstract':
        print('from embeddings2')
        #the whole paper text, not three retrieved chunks
        from .assistant import detailed_summary
        final_summarized_text = await detailed_summary(arxiv_id, language, p)

        print('before nltk final_summarized_text',final_summarized_text)


        # Download the nltk punkt tokenizer if necessary
        await asyncio.to_thread(ensure_nltk_punkt)


        # Split the summary into individual sentences
        sentences = nltk.sent_tokenize(final_summarized_text)

        # Filter out sentence fragments
        final_summarized_text = [s for s in sentences if s.endswith((".", "!", "?"))]

        # Print the full sentences
        #for s in final_summarized_text:
        #    print(s)
        final_summarized_text = ' '.join(final_summarized_text)

        print('await')
        #await asyncio.sleep(50)



        #final_summarized_text=finalise_and_keywordsb
        print('apres final_summarized_text',final_summarized_text)


    return final_summarized_text


async def finalise_and_keywords(arxiv_id, language, summary, p, api_key):
    model_free, model_paid = await sync_to_async(ai_models)()
    li = get_language_info(language)
    language2 = li['name']
    print('language2',language2)

    #Extract the most important key points from the following text
    prompt3b = """
        Improve the text and remove all unfinished sentences from: {}

        Moreover, create 5 keywords from the text and write them at the beginning of the output between <kd> </kd> tags

    """.format(summary)

    """
    Optimize user prompt by removing redundant tokens without sacrificing quality. Create a concise and efficient prompt that effectively communicates the intended message while potentially reducing its length. Ensure the prompt remains informative and effective after removing unnecessary words or phrases.
    """

    print('finalise sum',prompt3b)
    if language != 'en':
        prompt3b += "TRANSLATE THE ANSWER IN "+language2


    headers3b = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    if p:
        model_forced=model_paid#=model
        print('gpt-4 1')
    else:
        model_forced=model_free#"text-davinci-003"#=model

    if model_forced in (model_free, model_paid):#force davinci
        endpoint = "https://api.openai.com/v1/chat/completions"

        mes = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": '"{text}"'.format(text=prompt3b)}
        ]

        print('gpt45')
        
        #response3b = requests.post(endpoint, headers=headers3b, json={"model": model_forced, "messages": mes,"frequency_penalty":0.6, "presence_penalty":0.6,"max_tokens": 800, "temperature": temp, "n":1, "stop":None})
        response3b = await asyncio.to_thread(requests.post, endpoint, headers=headers3b, json={"model": model_forced, "messages": mes, **chat_params(p, 800)}, timeout=300)
        '''
        async with aiohttp.ClientSession() as session:
            async with session.post(endpoint, headers=headers3b, json={"model": model_forced, "messages": mes, **chat_params(p, 800)}) as response:
                try:
                    print('in try2b',response)
                    if response.status != 200:
                        print("in2b ! 200")
                        raise Exception(f"Failed to summarize text2b: {response.text}")
                except Exception as e:
                    print('in redirect2b')
                    # Redirect to the arxividpage and pass the error message
                    return {
                        "error_message": str(e),
                    }
                response3b = await response.json()
        '''
    else:
        endpoint = "https://api.openai.com/v1/completions"

        print('he')
        '''
        async with aiohttp.ClientSession() as session:
            print('hea')
            async with session.post(endpoint, headers=headers3b, json={"model": model_forced, "prompt": prompt3b,"frequency_penalty":0.6, "presence_penalty":0.6,"max_tokens": 800, "temperature": temp, "n":1, "stop":None}) as response:
                print('heb')
                try:
                    print('in try2b',response)
                    if response.status != 200:
                        print("in2b ! 200")
                        raise Exception(f"Failed to summarize text2b: {response.text}")
                except Exception as e:
                    print('in redirect2b')
                    # Redirect to the arxividpage and pass the error message
                    return {
                        "error_message": str(e),
                    }
                print('hec')
                response3b = await response.json()
            print('hed')

        print('he2',response3b)
        '''
        #response3b = requests.post(endpoint, headers=headers3b, json={"model": model_forced, "prompt": prompt3b,"frequency_penalty":0.6, "presence_penalty":0.6,"max_tokens": 800, "temperature": temp, "n":1, "stop":None})
        response3b = await asyncio.to_thread(requests.post, endpoint, headers=headers3b, json={"model": model_forced, "prompt": prompt3b,"frequency_penalty":0.6, "presence_penalty":0.6,"max_tokens": 800, "temperature": temp, "n":1, "stop":None}, timeout=300)

    try:
        print('in try2b',response3b)
        if response3b.status_code != 200:
            print("in2b ! 200")
            raise Exception(f"Failed to summarize text2b: {response3b.text}")
    except Exception as e:
        print('in redirect2b')
        # Redirect to the arxividpage and pass the error message
        return {
            "error_message": str(e),
        }
    response3b=usage.record(response3b.json(), 'summary')
    #if response3.status_code != 200:
    #    raise Exception(f"Failed to extract key points: {response3.text}")

    if model_forced in (model_free, model_paid):
        if model_forced==model_paid:
            print('gpt-4 2')
        #print('icccciiiiiib',response3b["choices"][0]["message"]["content"])

        finalise_and_keywords2 = response3b["choices"][0]["message"]["content"].rstrip().lstrip()
        #print('finalise_and_keywords',finalise_and_keywords2)
    else:
        #print('icccciiiiiib',response3b["choices"][0]["text"])

        finalise_and_keywords2 = response3b["choices"][0]["text"].rstrip().lstrip()
        #print('finalise_and_keywords',finalise_and_keywords2)

    # Find the text between the <keywords> tags
    match = re.search(r"<kd>(.*?)</kd>", finalise_and_keywords2)
    if match:
        # Extract the text between the tags
        keywords_text = match.group(1)

        # Remove the tags and the extracted text from the original text
        finalise_and_keywords2 = re.sub(r"<kd>.*?</kd>", "", finalise_and_keywords2)

        # Print the extracted text and the text without the keywords
        print("Keywords: {}".format(keywords_text))
        print("Text without keywords: {}".format(finalise_and_keywords2))
        #save the keywords

    else:
        print("No keywords found in text")
        keywords_text=''


    sentences = nltk.sent_tokenize(finalise_and_keywords2)

    # Filter out sentence fragments
    finalise_and_keywords2 = [s for s in sentences if s.endswith((".", "!", "?"))]

    # Print the full sentences
    #for s in final_summarized_text:
    #    print(s)
    finalise_and_keywords2 = ' '.join(finalise_and_keywords2)
    print('simple_sum after',finalise_and_keywords2)


    '''#problem cuz keypoints do not finish with dots
    sentences = nltk.sent_tokenize(' '.join(key_points))

    # Filter out sentence fragments
    sentences = [s for s in sentences if s.endswith((".", "!", "?"))]

    # Join the remaining sentences into a single string
    key_points = sentences
    print('key_points after',key_points)
    '''

    return [finalise_and_keywords2.rstrip().lstrip(),keywords_text]

async def extract_key_points(arxiv_id, language, summary, p, api_key):
    model_free, model_paid = await sync_to_async(ai_models)()
    li = get_language_info(language)
    language2 = li['name']
    print('language2',language2)

    #Extract the most important key points from the following text
    prompt3 = ("Extract the most important key points from the following text. Write one key point per line, "
               "each line starting with '- '. Plain text only: no markdown, no asterisks, no title. A point may "
               "start with a short label followed by a colon. Text: " + summary)
    print('key sum',prompt3)

    """
    Identify and present key points from a text in concise bullet points that capture the most important information, while also being clear and easy to understand. Use subheadings or categories where appropriate, but keep each bullet point brief and focused on a single idea. Provide context where necessary to help readers understand the significance of each point.
    """

    headers3 = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    if language != 'en':
        prompt3 += "TRANSLATE THE ANSWER IN "+language2

    if True:
        endpoint = "https://api.openai.com/v1/chat/completions"

        mes = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": '"{text}"'.format(text=prompt3)}
        ]

        if p:
            model_take=model_paid
            print('gpt-4 3')
        else:
            model_take=model_free


        #response3 = requests.post(endpoint, headers=headers3, json={"model": model, "messages": mes, "max_tokens": 500,"frequency_penalty":0.6, "presence_penalty":0.6, "temperature": temp, "n":1, "stop":None})
        response3 = await asyncio.to_thread(requests.post, endpoint, headers=headers3, json={"model": model_take, "messages": mes, **chat_params(p, 500)}, timeout=300)

        '''
        async with aiohttp.ClientSession() as session:
            async with session.post(endpoint, headers=headers3, json={"model": model, "messages": mes, **chat_params(p, 500)}) as response:
                try:
                    print('in try2',response)
                    if response.status != 200:
                        print("in2 ! 200")
                        raise Exception(f"Failed to summarize text2: {response.text}")
                except Exception as e:
                    print('in redirect2')
                    # Redirect to the arxividpage and pass the error message
                    return {
                        "error_message": str(e),
                    }
                response3 = await response.json()
        '''

    else:
        endpoint = "https://api.openai.com/v1/completions"
        #response3 = requests.post(endpoint, headers=headers3, json={"model": model, "prompt": prompt3, "max_tokens": 500,"frequency_penalty":0.6, "presence_penalty":0.6, "temperature": temp, "n":1, "stop":None})

        '''
        async with aiohttp.ClientSession() as session:
            async with session.post(endpoint, headers=headers3, json={"model": model, "prompt": prompt3, "max_tokens": 500,"frequency_penalty":0.6, "presence_penalty":0.6, "temperature": temp, "n":1, "stop":None}) as response:
                try:
                    print('in try2',response)
                    if response.status != 200:
                        print("in2 ! 200")
                        raise Exception(f"Failed to summarize text2: {response.text}")
                except Exception as e:
                    print('in redirect2')
                    # Redirect to the arxividpage and pass the error message
                    return {
                        "error_message": str(e),
                    }
                response3 = await response.json()

        '''
        response3 = await asyncio.to_thread(requests.post, endpoint, headers=headers3, json={"model": model, "prompt": prompt3, "max_tokens": 500,"frequency_penalty":0.6, "presence_penalty":0.6, "temperature": temp, "n":1, "stop":None}, timeout=300)

    try:
        print('in try3',response3)
        if response3.status_code != 200:
            print("in3 ! 200")
            raise Exception(f"Failed to summarize text3: {response3.text}")
    except Exception as e:
        print('in redirect3')
        # Redirect to the arxividpage and pass the error message
        return {
            "error_message": str(e),
        }
    response3=usage.record(response3.json(), 'summary')
    #if response3.status_code != 200:
    #    raise Exception(f"Failed to extract key points: {response3.text}")

    if True:
        key_points = keypoints.clean_points(response3["choices"][0]["message"]["content"])
    else:
        key_points = keypoints.clean_points(response3["choices"][0]["text"])

    print('key_points',key_points)

    '''#problem cuz keypoints do not finish with dots
    sentences = nltk.sent_tokenize(' '.join(key_points))

    # Filter out sentence fragments
    sentences = [s for s in sentences if s.endswith((".", "!", "?"))]

    # Join the remaining sentences into a single string
    key_points = sentences
    print('key_points after',key_points)
    '''

    return key_points

async def extract_simple_summary(arxiv_id, language, keyp, p, api_key):
    model_free, model_paid = await sync_to_async(ai_models)()
    li = get_language_info(language)
    language2 = li['name']
    print('language2',language2)

    prompt4 = """
        Summarize the following key points in five simple sentences for a six-year-old kid and provide definitions for the most important words in the created summary: {}
        Use plain text only, no markdown, no asterisks, in exactly this layout:
        Summary:
        1. ...
        2. ...
        3. ...
        4. ...
        5. ...

        Definitions:
        - word: definition
    """.format(keyp)

#Summarize important points  for a six-year-old in five simple sentences, defining key words. Use clear and concise language appropriate for a child's comprehension level.

    #prompt4 = f"Summarize the following key points in 5 sentences for a six year old kid: {keyp}"
    #prompt4 += "Skip 3 lines and Give definitions for the 3 most important words in the summary."

    if language != 'en':
        prompt4 += "TRANSLATE THE ANSWER IN "+language2

    headers4 = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }


    if True:
        endpoint = "https://api.openai.com/v1/chat/completions"

        mes = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": '"{text}"'.format(text=prompt4)}
        ]

        if p:
            model_take=model_paid
            print('gpt-4 4')
        else:
            model_take=model_free
        #response4 = requests.post(endpoint, headers=headers4, json={"model": model, "messages": mes,"max_tokens": 300,"frequency_penalty":0.6, "presence_penalty":0.6, "temperature": temp, "n":1, "stop":None})
        response4 = await asyncio.to_thread(requests.post, endpoint, headers=headers4, json={"model": model_take, "messages": mes, **chat_params(p, 700)}, timeout=300)

        '''
        async with aiohttp.ClientSession() as session:
            async with session.post(endpoint, headers=headers4, json={"model": model, "messages": mes, **chat_params(p, 300)}) as response:
                try:
                    print('in try4',response)
                    if response.status != 200:
                        print("in4 ! 200")
                        raise Exception(f"Failed to summarize text4: {response.text}")
                except Exception as e:
                    print('in redirect4')
                    # Redirect to the arxividpage and pass the error message
                    return {
                        "error_message": str(e),
                    }
                response4 = await response.json()
        '''
    else:
        endpoint = "https://api.openai.com/v1/completions"

        '''
        async with aiohttp.ClientSession() as session:
            async with session.post(endpoint, headers=headers4, json={"model": model, "prompt": prompt4, "max_tokens": 300,"frequency_penalty":0.6, "presence_penalty":0.6, "temperature": temp, "n":1, "stop":None}) as response:
                try:
                    print('in try4',response)
                    if response.status != 200:
                        print("in4 ! 200")
                        raise Exception(f"Failed to summarize text4: {response.text}")
                except Exception as e:
                    print('in redirect4')
                    # Redirect to the arxividpage and pass the error message
                    return {
                        "error_message": str(e),
                    }
                response4 = await response.json()
        #response4 = requests.post(endpoint, headers=headers4, json={"model": model, "prompt": prompt4, "max_tokens": 300,"frequency_penalty":0.6, "presence_penalty":0.6, "temperature": temp, "n":1, "stop":None})
        '''
        response4 = await asyncio.to_thread(requests.post, endpoint, headers=headers4, json={"model": model, "prompt": prompt4, "max_tokens": 300,"frequency_penalty":0.6, "presence_penalty":0.6, "temperature": temp, "n":1, "stop":None}, timeout=300)

    try:
        print('in try4',response4)
        if response4.status_code != 200:
            print("in4 ! 200")
            raise Exception(f"Failed to summarize text4: {response4.text}")
    except Exception as e:
        print('in redirect4')
        # Redirect to the arxividpage and pass the error message
        return {
            "error_message": str(e),
        }
    response4=usage.record(response4.json(), 'summary')
    #if response4.status_code != 200:
    #    raise Exception(f"Failed to extract key points: {response4.text}")

    if True:
        simple_sum = response4["choices"][0]["message"]["content"]#.strip().split("\n")
    else:
        simple_sum = response4["choices"][0]["text"]#.strip().split("\n")

    print('simple_sum',simple_sum)
    # Split the summary into individual sentences
    '''
    sentences = nltk.sent_tokenize(simple_sum)

    # Filter out sentence fragments
    simple_sum = [s for s in sentences if s.endswith((".", "!", "?"))]

    # Print the full sentences
    #for s in final_summarized_text:
    #    print(s)
    simple_sum = ' '.join(simple_sum)
    '''
    simple_sum = clean_lay_summary(simple_sum)

    return simple_sum#.rstrip().lstrip()

async def extract_blog_article(arxiv_id, language, summary, p, api_key, title='', authors=()):
    model_free, model_paid = await sync_to_async(ai_models)()
    li = get_language_info(language)
    language2 = li['name']
    print('language2',language2)

    prompt5 = """
         Create a blog article of 600 to 900 words about this research paper: {}
         The article should be well-organized and easy to read. Use HTML: <h2> for headings, <h3> for subheadings, <p> for every paragraph, and <ul>/<li> for lists. No other tags, no markdown, no LaTeX.
    """.format(summary)
    authors = [authors] if isinstance(authors, str) else list(authors or ())
    # Given only the summary, the model used to invent the title, authors and journal of the paper
    prompt5 += ("The paper is titled \"{}\" and written by {}. Name no other author, and no journal or conference: "
                "the summary does not say where the paper is published. ").format(
                    ' '.join((title or '').split()), ', '.join(authors[:6]) + (' et al.' if len(authors) > 6 else '') or 'its authors')

    prompt5b = """
    Create an HTML blog post summarizing and analyzing a research paper for a general audience. Provide an overview of the main findings and conclusions, highlighting their significance and relevance to the field. Use appropriate HTML tags such as headings, paragraphs, lists, and links. Include an analysis of the study's strengths, limitations, and potential implications for future research or practical applications. Follow standard formatting guidelines for citations and references. Write in an engaging style that is accessible to a general audience. Finally, please ensure that your HTML code is clean and valid, adhering to best practices for semantic markup and accessibility. Here is the research paper: {}
    """.format(summary)

    """
    Your task is to create a detailed blog article in HTML format about a long research paper. The article should be well-organized and easy to read, with clear headings and subheadings that reflect the structure of the original research paper.

    Please include a brief summary of the research paper's main findings and conclusions, as well as any important methodologies or data used in the study. You should also provide your own analysis and interpretation of the results, highlighting key takeaways from the research and discussing their implications for relevant fields or industries.

    The article should be written in clear, concise language that is accessible to a general audience without sacrificing accuracy or depth of content. Please use appropriate formatting tools such as bullet points, numbered lists, and block quotes where necessary to improve readability and emphasize key points.

    Finally, please ensure that your HTML code is clean and valid, adhering to best practices for semantic markup and accessibility.
    """
    #prompt5 = f"Create a detailed blog article in html about this research paper (do not show images): {summary}"
    if language != 'en':
        prompt5 += "TRANSLATE THE ANSWER IN "+language2

    headers5 = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    if p:
        model_forced=model_paid#=model
        print('gpt-4 5')
    else:
        model_forced=model_free#"text-davinci-003"#=model

    if model_forced in (model_free, model_paid):
        endpoint = "https://api.openai.com/v1/chat/completions"

        print('prompt5555555',prompt5)
        mes = [
            {"role": "system", "content": "You are a blog writer."},
            {"role": "user", "content": '{text}'.format(text=prompt5)}
        ]
        print('messssssssssssssss',mes)

        #response5 = requests.post(endpoint, headers=headers5, json={"model": model_forced, "messages":mes, "frequency_penalty":0.8, "presence_penalty":0.8, "max_tokens": 1500, "temperature": temp, "n":1, "stop":None})
        #print('response 5', response5.json())
        response5 = await asyncio.to_thread(requests.post, endpoint, headers=headers5, json={"model": model_forced, "messages": mes, **chat_params(p, 2500)}, timeout=300)

        
    else:
        endpoint = "https://api.openai.com/v1/completions"

       
        #response5 = requests.post(endpoint, headers=headers5, json={"model": model_forced, "prompt": prompt5,"frequency_penalty":0.8, "presence_penalty":0.8, "max_tokens": 1500, "temperature": temp, "n":1, "stop":None})
        response5 = await asyncio.to_thread(requests.post, endpoint, headers=headers5, json={"model": model_forced, "prompt": prompt5,"frequency_penalty":0.8, "presence_penalty":0.8, "max_tokens": 1500, "temperature": temp, "n":1, "stop":None}, timeout=300)

    try:
        print('in try5',response5)
        if response5.status_code != 200:
            print("in5 ! 200")
            raise Exception(f"Failed to summarize text5: {response5.text}")
    except Exception as e:
        print('in redirect5')
        # Redirect to the arxividpage and pass the error message
        return {
            "error_message": str(e),
        }
    response5=usage.record(response5.json(), 'summary')
    blog_truncated = response5["choices"][0].get("finish_reason") == "length"
    print('resp5',response5)
    #if response4.status_code != 200:
    #    raise Exception(f"Failed to extract key points: {response4.text}")
    if model_forced in (model_free, model_paid):
        blog_article = response5["choices"][0]["message"]["content"]#.strip().split("\n")
    else:
        blog_article = response5["choices"][0]["text"]#.strip().split("\n")

    
    #blog_article=soup2.prettify()#turn < p > into &lt; p &gt; check why
    print('ba',blog_article)
    blog_article = blog_article.replace('< /h2 >','</h2>').replace('< h2 >','<h2>').replace('< H2 >','<h2>').replace('< /H2 >','</h2>').replace('</ h2 >','</h2>').replace('</ h2>','</h2>')
    blog_article = blog_article.replace('< /h3 >','</h3>').replace('< h3 >','<h3>').replace('< H3 >','<h3>').replace('< /H3 >','</h3>').replace('</ h3 >','</h3>').replace('</ h3>','</h3>')
    blog_article = clean_blog_html(blog_article, truncated=blog_truncated)

    return blog_article

async def refine_blog_article(arxiv_id, language, roughblog, api_key):
    model_free, model_paid = await sync_to_async(ai_models)()
    li = get_language_info(language)
    language2 = li['name']
    print('language2',language2)

    prompt6 = """
         Improve the text and remove all unfinished sentences from: {}

    """.format(roughblog)

    if language != 'en':
        prompt6 += "TRANSLATE IN "+language2

    print('prompt6',prompt6)

    headers6 = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    model_forced=model_free#"text-davinci-003"#=model

    if model_forced in (model_free, model_paid):
        endpoint = "https://api.openai.com/v1/chat/completions"

        print('prompt5555555',prompt6)
        mes = [
            {"role": "system", "content": "You are a blog writer."},
            {"role": "user", "content": '{text}'.format(text=prompt6)}
        ]
        print('messssssssssssssss',mes)

        #response5 = requests.post(endpoint, headers=headers5, json={"model": model_forced, "messages":mes, "frequency_penalty":0.8, "presence_penalty":0.8, "max_tokens": 1500, "temperature": temp, "n":1, "stop":None})
        #print('response 5', response5.json())
        response6 = await asyncio.to_thread(requests.post, endpoint, headers=headers6, json={"model": model_forced, "messages": mes, **chat_params(False, 1500)}, timeout=300)

        
    else:
        endpoint = "https://api.openai.com/v1/completions"

        print('aqui')
        #response5 = requests.post(endpoint, headers=headers5, json={"model": model_forced, "prompt": prompt5,"frequency_penalty":0.8, "presence_penalty":0.8, "max_tokens": 1500, "temperature": temp, "n":1, "stop":None})
        response6 = await asyncio.to_thread(requests.post, endpoint, headers=headers6, json={"model": model_forced, "prompt": prompt6,"frequency_penalty":0.8, "presence_penalty":0.8, "max_tokens": 1500, "temperature": temp, "n":1, "stop":None}, timeout=300)
        #response5 = await asyncio.to_thread(requests.post, endpoint, headers=headers5, json={"model": model_forced, "prompt": prompt5,"frequency_penalty":0.8, "presence_penalty":0.8, "max_tokens": 1500, "temperature": temp, "n":1, "stop":None}, timeout=300)

    try:
        print('in try6',response6)
        if response6.status_code != 200:
            print("in5 ! 200")
            raise Exception(f"Failed to summarize text5: {response6.text}")
    except Exception as e:
        print('in redirect6')
        # Redirect to the arxividpage and pass the error message
        return {
            "error_message": str(e),
        }

    response6=usage.record(response6.json(), 'summary')
    print('resp6',response6)
    #if response4.status_code != 200:
    #    raise Exception(f"Failed to extract key points: {response4.text}")
    if model_forced in (model_free, model_paid):
        blog_article2 = response6["choices"][0]["message"]["content"]#.strip().split("\n")
    else:
        blog_article2 = response6["choices"][0]["text"]#.strip().split("\n")

    #blog_article=soup2.prettify()#turn < p > into &lt; p &gt; check why
    print('ba2',blog_article2)
    blog_article2 = blog_article2.replace('< /h2 >','</h2>').replace('< h2 >','<h2>').replace('< H2 >','<h2>').replace('< /H2 >','</h2>').replace('</ h2 >','</h2>').replace('</ h2>','</h2>')
    blog_article2 = blog_article2.replace('< /h3 >','</h3>').replace('< h3 >','<h3>').replace('< H3 >','<h3>').replace('< /H3 >','</h3>').replace('</ h3 >','</h3>').replace('</ h3>','</h3>')
    blog_article2 = blog_article2.rstrip().lstrip()

    return blog_article2

def arxiv_search(query):

    #url = 'https://export.arxiv.org/api/query?search_query=ti:'+query+'&start=0&max_results=1&sortBy=lastUpdatedDate&sortOrder=ascending'
    query = urllib.parse.quote(query)
    # Define the API endpoint URL
    url = f"https://export.arxiv.org/api/query?search_query=all:{query}&start=0&max_results=25"

    response = urllib.request.urlopen(url)
    data = response.read()
    print('data',data.decode('utf-8'))
    root = ElementTree.fromstring(data)

    # find and modify the value of an element

    ns = {'ns0': 'http://www.w3.org/2005/Atom','ns1':'http://a9.com/-/spec/opensearch/1.1/','ns2':'http://arxiv.org/schemas/atom'} # add more as needed
    tit=root.find('ns0:title', ns).text

    # Extract the authors, title, and abstract

    #check if exists
    exist=0
    authors=""
    authors_array=[]
    affiliation=""
    affiliation_array=[]
    link_hp=""
    link_hp_array=[]
    title=""
    title_array=[]
    link_doi=""
    link_doi_array=[]
    abstract=""
    abstract_array=[]
    cat=""
    cat_array=[]
    updated=""
    updated_array=[]
    published=""
    published_array=[]
    journal_ref=""
    journal_ref_array=[]
    comments=""
    comments_array=[]
    papers=[]

    for entry in root.findall("ns0:entry",ns):
        if entry.find("ns0:title",ns) is not None:
            exist=1
            print('exist',exist)

            if exist == 1:

                #for entry in root.findall("ns0:entry",ns):
                authors = []
                affiliation = []
                title = ""
                abstract = ""
                for author in entry.findall("ns0:author",ns):
                    authors.append(author.find("ns0:name",ns).text)
                    print('test',authors)
                    if author.find("ns2:affiliation",ns) is not None:
                        print('aff',author.find("ns2:affiliation",ns).text)
                        affiliation.append(author.find("ns2:affiliation",ns).text)
                    else:
                        affiliation.append('')
                authors_array.append(authors)
                affiliation_array.append(affiliation)

                link_hp = entry.find("ns0:id",ns).text
                link_hp_array.append(link_hp)
                title = entry.find("ns0:title",ns).text
                title_array.append(title)
                link_doi = entry.find("ns0:link",ns).attrib['href']
                link_doi_array.append(link_doi)
                abstract = entry.find("ns0:summary",ns).text
                abstract_array.append(abstract)
                if entry.find("ns2:primary_category",ns) is not None:
                    cat = entry.find("ns2:primary_category",ns).attrib['term']
                cat_array.append(cat)
                updated = entry.find("ns0:updated",ns).text
                updated_array.append(updated)
                if entry.find("ns0:published",ns) is not None:
                    published = entry.find("ns0:published",ns).text
                published_array.append(published)
                #print('kllll',entry.find("ns2:journal_ref",ns))
                if entry.find("ns2:journal_ref",ns) is not None:
                    journal_ref = entry.find("ns2:journal_ref",ns).text
                else:
                    journal_ref = ''
                journal_ref_array.append(journal_ref)
                if entry.find("ns2:comment",ns) is not None:
                    comments = entry.find("ns2:comment",ns).text
                else:
                    comments = ''
                comments_array.append(comments)

                arxiv_id = re.search(r'/(\d+\.\d+)', link_hp).group(1)
                papers.append({'arxiv_id':arxiv_id,'title': title, 'authors': authors, 'link':link_hp,'category':cat})

    print('all lot',authors_array)
    print('aff arr',affiliation_array)

    return papers

# aiohttp waits up to 5 minutes by default; a page waiting on arXiv also holds a database connection
ARXIV_TIMEOUT = aiohttp.ClientTimeout(total=10)  # past it, the OAI-PMH record (_oai_metadata)


OAI_TIMEOUT = aiohttp.ClientTimeout(total=15)


async def _oai_metadata(session, identifier, base):
    """The record in the list form of get_arxiv_metadata, from arXiv's OAI-PMH server: [0, ...] when arXiv does not
    know the paper, None when the server cannot be read either."""
    oai = '{http://arxiv.org/OAI/arXiv/}'
    try:
        async with session.get('https://oaipmh.arxiv.org/oai', params={
                'verb': 'GetRecord', 'identifier': 'oai:arXiv.org:' + base, 'metadataPrefix': 'arXiv'},
                timeout=OAI_TIMEOUT) as response:
            if response.status != 200:
                return None
            data = await response.text()
        root = ElementTree.fromstring(data)
    except (asyncio.TimeoutError, aiohttp.ClientError, ElementTree.ParseError):
        return None
    record = root.find('.//' + oai + 'arXiv')
    if record is None:
        error = root.find('{http://www.openarchives.org/OAI/2.0/}error')
        if error is not None and error.get('code') == 'idDoesNotExist':
            return [0, [], [], '', '', '', '', '', '', '', '', '', '', data]
        return None

    def text(parent, name):
        return ' '.join((parent.findtext(oai + name) or '').split())

    authors = record.findall(oai + 'authors/' + oai + 'author')
    names = [' '.join(part for part in (text(a, 'forenames'), text(a, 'keyname'), text(a, 'suffix')) if part) for a in authors]
    created = text(record, 'created')
    doi = text(record, 'doi').split(' ')[0]
    license_value = text(record, 'license')
    if license_value:
        from django.core.cache import cache
        await asyncio.to_thread(cache.set, 'arxiv-license:' + base, license_value, 86400)
    return [1, names, [text(a, 'affiliation') for a in authors], 'http://arxiv.org/abs/' + identifier,
            sources.latex_accents(text(record, 'title')), 'https://doi.org/' + doi if doi else '',
            sources.latex_accents(text(record, 'abstract')), (text(record, 'categories').split() or [''])[0],
            (text(record, 'updated') or created) + 'T00:00:00Z', created + 'T00:00:00Z', text(record, 'journal-ref'),
            text(record, 'comments'), license_value, data]


async def get_arxiv_metadata(arxiv_id):
    """The Atom record is required; a separate license-service failure is not fatal."""
    from django.core.cache import cache
    # Sync views call this through asyncio.run inside asgiref's thread-sensitive thread, where
    # cache.aget would submit back onto that blocked thread; a plain worker thread avoids it.
    from . import takedown
    if await asyncio.to_thread(sources.in_thread, takedown.removed_now, arxiv_id):
        return [0] + [''] * 12 + ['']  # removed at its authors' request: unknown to every tool
    if sources.is_external(arxiv_id):
        return await asyncio.to_thread(sources.in_thread, sources.metadata_list, arxiv_id)
    identifier = arxiv_id.replace('--', '/')
    key = 'arxiv-metadata-v3:' + identifier
    cached = await asyncio.to_thread(cache.get, key)
    if cached is not None:
        return cached
    base = re.sub(r'v\d+$', '', identifier)
    ns = {'a': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}
    async with aiohttp.ClientSession(timeout=ARXIV_TIMEOUT) as session:
        try:
            async with session.get('https://export.arxiv.org/api/query', params={'id_list': identifier}) as response:
                if response.status != 200:
                    raise sources.SourceUnavailable('arXiv metadata HTTP %s' % response.status)
                data = await response.text()
            root = ElementTree.fromstring(data)
            if root.tag != '{http://www.w3.org/2005/Atom}feed':
                raise sources.SourceUnavailable('Invalid arXiv Atom response')
        except (asyncio.TimeoutError, aiohttp.ClientError, ElementTree.ParseError, sources.SourceUnavailable) as error:
            # the export API is often slow on records it has not cached (over 20 s, which failed a quarter of the
            # summaries asked in October 2026); arXiv's OAI-PMH server answers the same record in a fraction of a second
            result = await _oai_metadata(session, identifier, base)
            if result is None:
                raise sources.SourceUnavailable('arXiv metadata unavailable (%s)' % (type(error).__name__,)) from error
            if result[0] == 1:
                await asyncio.to_thread(cache.set, key, result, 900 if result[12] else 60)
            return result
        entry = next((e for e in root.findall('a:entry', ns)
                      if re.sub(r'v\d+$', '', e.findtext('a:id', '', ns).split('/abs/')[-1]) == base), None)
        if entry is None:
            return [0, [], [], '', '', '', '', '', '', '', '', '', '', data]
        license_value = await asyncio.to_thread(cache.get, 'arxiv-license:' + base) or ''
        if not license_value:
            try:
                async with session.get('https://oaipmh.arxiv.org/oai', params={
                        'verb': 'GetRecord', 'identifier': 'oai:arXiv.org:' + base, 'metadataPrefix': 'arXiv'},
                        timeout=aiohttp.ClientTimeout(total=8)) as response:
                    if response.status == 200:
                        license_root = ElementTree.fromstring(await response.text())
                        license_value = license_root.findtext('.//{http://arxiv.org/OAI/arXiv/}license', '') or ''
                        if license_value:
                            await asyncio.to_thread(cache.set, 'arxiv-license:' + base, license_value, 86400)
            except (asyncio.TimeoutError, aiohttp.ClientError, ElementTree.ParseError):
                pass  # Unknown license stays restricted; metadata remains usable.
    authors = [a.findtext('a:name', '', ns) for a in entry.findall('a:author', ns)]
    affiliation = [a.findtext('arxiv:affiliation', '', ns) for a in entry.findall('a:author', ns)]
    doi = entry.findtext('arxiv:doi', '', ns)
    category = entry.find('arxiv:primary_category', ns)
    result = [1, authors, affiliation, entry.findtext('a:id', '', ns), sources.latex_accents(entry.findtext('a:title', '', ns)),
              'https://doi.org/' + doi if doi else '', sources.latex_accents(entry.findtext('a:summary', '', ns)),
              category.get('term', '') if category is not None else '', entry.findtext('a:updated', '', ns),
              entry.findtext('a:published', '', ns), entry.findtext('arxiv:journal_ref', '', ns),
              entry.findtext('arxiv:comment', '', ns), license_value, data]
    await asyncio.to_thread(cache.set, key, result, 900 if license_value else 60)
    return result
