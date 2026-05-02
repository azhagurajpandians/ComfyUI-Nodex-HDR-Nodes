from server import PromptServer
from aiohttp import web
import os
import folder_paths

@PromptServer.instance.routes.get("/nodex_hdr/view")
async def view_hdr(request):
    filename = request.rel_url.query.get("filename")
    if not filename:
        return web.Response(status=400, text="No filename provided")
    
    # Files are saved in the temp folder
    temp_dir = folder_paths.get_temp_directory()
    filepath = os.path.join(temp_dir, filename)
    
    if not os.path.exists(filepath):
        return web.Response(status=404, text="File not found")
        
    return web.FileResponse(filepath)
