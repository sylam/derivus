import { BOOK_DOCUMENT, failure, getBook, saveFile } from '../api';
import { BACK_TO_BOOK, fileName, LOCAL_COPY_NOTE } from '../desk';
import { bookLoaded, useApp } from '../state';
import type { JobDoc } from '../types';

/** Where the document comes from: the book the service serves, kept fresh by the etag poll in App,
 * or a local job file opened in this browser as a read-only copy until the user steps back. */
export function DocumentLoader() {
  const { state, dispatch } = useApp();

  async function openFile(file: File) {
    let doc: JobDoc;
    try {
      doc = JSON.parse(await file.text()) as JobDoc;
    } catch (error) {
      dispatch({ type: 'DOC_FAILED', error: `${file.name} is not valid JSON: ${error}` });
      return;
    }
    dispatch({
      type: 'DOC_LOADED', doc, source: { kind: 'local', name: file.name, note: LOCAL_COPY_NOTE },
    });
  }

  async function backToBook() {
    try {
      dispatch(bookLoaded(await getBook()));
    } catch (error) {
      dispatch({ type: 'DOC_FAILED', error: failure(error).error });
    }
  }

  return (
    <>
      {state.source?.kind === 'book' && (
        <>
          <span className="source-chip" title={state.source.path}>
            ● {`live book · ${fileName(state.source.path)}`}
          </span>
          <button className="ghost"
                  title="the served document as the file it is, every edit made to it included"
                  onClick={() => saveFile(BOOK_DOCUMENT).catch(
                    (error) => dispatch({ type: 'DOC_FAILED', error: failure(error).error }))}>
            download job</button>
        </>
      )}
      {state.source?.kind === 'local' && (
        <>
          <span className="source-chip local">local · {state.source.name}</span>
          <button className="ghost" onClick={backToBook}
                  title="leave this read-only copy and show the book the service serves">
            {BACK_TO_BOOK}
          </button>
        </>
      )}
      <label className="filelabel">
        open a job file
        <input
          type="file"
          accept=".json,application/json"
          onChange={(e) => {
            // emptied once read, so the file just chosen can be chosen again
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) openFile(file);
          }}
        />
      </label>
    </>
  );
}
